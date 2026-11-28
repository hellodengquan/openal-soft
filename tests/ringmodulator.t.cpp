/**
 * Tests for the ring modulator effect (AL_EFFECT_RING_MODULATOR).
 *
 * The ring modulator multiplies its (high-pass filtered) input by a carrier
 * oscillator. For a sinusoidal input at frequency f and a carrier with
 * harmonic amplitudes C(n), the output spectrum contains sidebands at
 * f +/- n*f_c, each with an amplitude proportional to |C(n)|. The tests below
 * render through a loopback device and check those acoustic properties, which
 * are independent of the internal oscillator implementation:
 *
 *  1. The sideband positions follow the carrier frequency, and their relative
 *     strengths follow the chosen carrier waveform's harmonic series.
 *  2. Raising the effect's input high-pass cutoff attenuates input tones
 *     below the cutoff without moving any spectral lines, while retuning the
 *     carrier moves the lines without changing their levels.
 *
 * The dry path is muted with a zero-gain direct low-pass filter so only the
 * effect's wet output is analyzed.
 */

#include <gtest/gtest.h>

#include <AL/al.h>
#include <AL/alc.h>
#include <AL/alext.h>
#include <AL/efx.h>

#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>
#include <vector>

namespace {

constexpr auto SampleRate = 48000;
constexpr auto ToneLength = SampleRate;  /* One second: an exact number of periods. */
constexpr auto PrerollSamples = 8192;    /* Let the gain ramp and filters settle. */
constexpr auto AnalysisSamples = 9600;   /* 0.2s, giving 5Hz analysis bins. */
constexpr auto Pi = std::numbers::pi_v<double>;

/* Sidebands below this level are treated as absent. The measured noise floor
 * of the float render is a few micro-units, while the weakest sideband checked
 * is about 0.02.
 */
constexpr auto SilenceThreshold = 0.008;

using SampleBuffer = std::vector<float>;

struct ToneSpec {
    double FrequencyA;
    double FrequencyB; /* 0 for a single tone. */
    float Amplitude;
};

struct RingModSpec {
    ALint Waveform;
    float CarrierFrequency;
    float HighPassCutoff;
};


auto BuildTone(ToneSpec const &tone) -> SampleBuffer
{
    auto samples = SampleBuffer(ToneLength);
    for(auto i = std::size_t{0}; i < samples.size(); ++i)
    {
        auto const t = static_cast<double>(i) / SampleRate;
        auto value = tone.Amplitude * std::sin(2.0*Pi*tone.FrequencyA * t);
        if(tone.FrequencyB > 0.0)
            value += tone.Amplitude * std::sin(2.0*Pi*tone.FrequencyB * t);
        samples[i] = static_cast<float>(value);
    }
    return samples;
}

/* Magnitude of the DFT component at the given frequency. Frequencies are
 * chosen on analysis-bin boundaries so there is no windowing leakage.
 */
auto MagnitudeAt(std::span<const float> samples, double frequency) -> double
{
    auto re = 0.0;
    auto im = 0.0;
    for(auto i = std::size_t{0}; i < samples.size(); ++i)
    {
        auto const phase = 2.0*Pi*frequency * static_cast<double>(i) / SampleRate;
        re += static_cast<double>(samples[i]) * std::cos(phase);
        im -= static_cast<double>(samples[i]) * std::sin(phase);
    }
    return 2.0*std::hypot(re, im) / static_cast<double>(samples.size());
}

/* Average level of the two sidebands at |f - n*fc| and f + n*fc. */
auto SidebandLevel(std::span<const float> samples, double tone, double carrier, int order)
    -> double
{
    auto const offset = static_cast<double>(order) * carrier;
    auto const lower = std::abs(tone - offset);
    auto const upper = tone + offset;

    if(lower < 1e-9)
        return MagnitudeAt(samples, upper);
    return 0.5*(MagnitudeAt(samples, lower) + MagnitudeAt(samples, upper));
}

/* Geometric mean of a pair of sideband levels, used for comparisons. */
auto PairLevel(std::span<const float> samples, double f0, double f1) -> double
{
    return std::sqrt(MagnitudeAt(samples, f0) * MagnitudeAt(samples, f1));
}


/* Owns the OpenAL objects for one render, releasing them in a safe order. */
struct RenderChain {
    ALuint Buffer{0};
    ALuint Source{0};
    ALuint Effect{0};
    ALuint Slot{0};
    ALuint DirectFilter{0};

    ~RenderChain()
    {
        if(Source) alDeleteSources(1, &Source);
        if(Buffer) alDeleteBuffers(1, &Buffer);
        if(DirectFilter) alDeleteFilters(1, &DirectFilter);
        if(Slot) alDeleteAuxiliaryEffectSlots(1, &Slot);
        if(Effect) alDeleteEffects(1, &Effect);
    }
};

/**
 * Renders the wet-only output of the ring modulator for a single or two-tone
 * input. Returns an empty buffer if the render could not be set up.
 */
auto RenderTone(ALCdevice *device, ToneSpec const &tone, RingModSpec const &fx) -> SampleBuffer
{
    auto const input = BuildTone(tone);
    auto chain = RenderChain{};

    /* Start from a clean error state so setup problems are attributed here. */
    alGetError();

    alGenBuffers(1, &chain.Buffer);
    alBufferData(chain.Buffer, AL_FORMAT_MONO_FLOAT32, input.data(),
        static_cast<ALsizei>(input.size() * sizeof(float)), SampleRate);

    alGenSources(1, &chain.Source);
    alSourcei(chain.Source, AL_BUFFER, static_cast<ALint>(chain.Buffer));

    alGenEffects(1, &chain.Effect);
    alEffecti(chain.Effect, AL_EFFECT_TYPE, AL_EFFECT_RING_MODULATOR);
    alEffecti(chain.Effect, AL_RING_MODULATOR_WAVEFORM, fx.Waveform);
    alEffectf(chain.Effect, AL_RING_MODULATOR_FREQUENCY, fx.CarrierFrequency);
    alEffectf(chain.Effect, AL_RING_MODULATOR_HIGHPASS_CUTOFF, fx.HighPassCutoff);

    alGenAuxiliaryEffectSlots(1, &chain.Slot);
    alAuxiliaryEffectSloti(chain.Slot, AL_EFFECTSLOT_EFFECT, static_cast<ALint>(chain.Effect));

    /* Mute the direct path; the send filter stays at unity gain. */
    alGenFilters(1, &chain.DirectFilter);
    alFilteri(chain.DirectFilter, AL_FILTER_TYPE, AL_FILTER_LOWPASS);
    alFilterf(chain.DirectFilter, AL_LOWPASS_GAIN, 0.0f);
    alSourcei(chain.Source, AL_DIRECT_FILTER, static_cast<ALint>(chain.DirectFilter));
    alSource3i(chain.Source, AL_AUXILIARY_SEND_FILTER, static_cast<ALint>(chain.Slot), 0,
        AL_FILTER_NULL);

    if(alGetError() != AL_NO_ERROR)
        return {};

    alSourcePlay(chain.Source);
    auto preroll = SampleBuffer(PrerollSamples);
    alcRenderSamplesSOFT(device, preroll.data(), PrerollSamples);

    auto output = SampleBuffer(AnalysisSamples);
    alcRenderSamplesSOFT(device, output.data(), AnalysisSamples);
    return output;
}


class RingModulatorTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        if(alcIsExtensionPresent(nullptr, "ALC_SOFT_loopback") != ALC_TRUE)
            GTEST_SKIP() << "ALC_SOFT_loopback is not available";

        mDevice = alcLoopbackOpenDeviceSOFT(nullptr);
        ASSERT_NE(mDevice, nullptr);

        if(alcIsExtensionPresent(mDevice, "ALC_EXT_EFX") != ALC_TRUE)
            GTEST_SKIP() << "ALC_EXT_EFX is not available";

        ALCint const attrs[] = {
            ALC_FORMAT_CHANNELS_SOFT, ALC_MONO_SOFT,
            ALC_FORMAT_TYPE_SOFT, ALC_FLOAT_SOFT,
            ALC_FREQUENCY, SampleRate,
            0
        };
        ASSERT_EQ(alcIsRenderFormatSupportedSOFT(mDevice, SampleRate, ALC_MONO_SOFT,
            ALC_FLOAT_SOFT), ALC_TRUE);

        mContext = alcCreateContext(mDevice, attrs);
        ASSERT_NE(mContext, nullptr);
        ASSERT_EQ(alcMakeContextCurrent(mContext), ALC_TRUE);

        /* The ring modulator may be disabled by the build or user config. */
        ALuint probe = 0;
        alGenEffects(1, &probe);
        if(probe)
        {
            alEffecti(probe, AL_EFFECT_TYPE, AL_EFFECT_RING_MODULATOR);
            auto const valid = alGetError() == AL_NO_ERROR;
            alDeleteEffects(1, &probe);
            if(!valid)
                GTEST_SKIP() << "The ring modulator effect is not available";
        }
        else
            GTEST_SKIP() << "Could not create an effect object";

        /* Unattenuated, distance-independent wet path. */
        alDistanceModel(AL_NONE);
        alListenerf(AL_GAIN, 1.0f);
    }

    void TearDown() override
    {
        if(mContext)
        {
            alcMakeContextCurrent(nullptr);
            alcDestroyContext(mContext);
            mContext = nullptr;
        }
        if(mDevice)
        {
            alcCloseDevice(mDevice);
            mDevice = nullptr;
        }
    }

    ALCdevice *mDevice{};
    ALCcontext *mContext{};
};

} // namespace


/**
 * The sidebands are at the input tone plus/minus the carrier frequency.
 * Changing the carrier frequency must move them, and a sinusoid carrier has
 * no harmonics, so no higher-order sidebands exist.
 */
TEST_F(RingModulatorTest, SidebandsFollowCarrierFrequency)
{
    auto const tone = ToneSpec{.FrequencyA=250.0, .FrequencyB=0.0, .Amplitude=0.4f};
    auto const at1kHz = RenderTone(mDevice, tone, RingModSpec{
        .Waveform=AL_RING_MODULATOR_SINUSOID, .CarrierFrequency=1000.0f,
        .HighPassCutoff=100.0f});
    auto const at1k5Hz = RenderTone(mDevice, tone, RingModSpec{
        .Waveform=AL_RING_MODULATOR_SINUSOID, .CarrierFrequency=1500.0f,
        .HighPassCutoff=100.0f});
    ASSERT_FALSE(at1kHz.empty());
    ASSERT_FALSE(at1k5Hz.empty());

    /* f0=250, fc=1000: sidebands at 750 and 1250 Hz. */
    EXPECT_GT(MagnitudeAt(at1kHz, 750.0), 0.1);
    EXPECT_GT(MagnitudeAt(at1kHz, 1250.0), 0.1);
    EXPECT_NEAR(MagnitudeAt(at1kHz, 750.0), MagnitudeAt(at1kHz, 1250.0),
        0.01*MagnitudeAt(at1kHz, 750.0));

    /* A sinusoid carrier contributes only its fundamental, so the +/-2fc and
     * +/-3fc sidebands are absent (1750/2250 and 2750/3250 Hz). */
    EXPECT_LT(MagnitudeAt(at1kHz, 1750.0), SilenceThreshold);
    EXPECT_LT(MagnitudeAt(at1kHz, 2250.0), SilenceThreshold);
    EXPECT_LT(MagnitudeAt(at1kHz, 2750.0), SilenceThreshold);
    EXPECT_LT(MagnitudeAt(at1kHz, 3250.0), SilenceThreshold);

    /* The dry input tone must not leak into the measurement. */
    EXPECT_LT(MagnitudeAt(at1kHz, 250.0), SilenceThreshold);

    /* f0=250, fc=1500: sidebands at 1250 and 1750 Hz. */
    EXPECT_GT(MagnitudeAt(at1k5Hz, 1250.0), 0.1);
    EXPECT_GT(MagnitudeAt(at1k5Hz, 1750.0), 0.1);

    /* The lines moved: 750 Hz is silent now, 1750 Hz has appeared. */
    EXPECT_LT(MagnitudeAt(at1k5Hz, 750.0), SilenceThreshold);
    EXPECT_LT(MagnitudeAt(at1kHz, 1750.0), SilenceThreshold);
    EXPECT_LT(MagnitudeAt(at1k5Hz, 2250.0), SilenceThreshold);
    EXPECT_LT(MagnitudeAt(at1k5Hz, 2750.0), SilenceThreshold);
    EXPECT_LT(MagnitudeAt(at1k5Hz, 3250.0), SilenceThreshold);
}


/**
 * The harmonic structure of the carrier must show up in the sidebands:
 *  - sine:     only the fundamental,
 *  - sawtooth: every harmonic with amplitude ~1/n,
 *  - square:   odd harmonics only with amplitude ~1/n.
 * The fundamental amplitudes must also match the waveforms' Fourier
 * coefficients (2/pi for a sawtooth, 4/pi for a square, relative to a sine).
 */
TEST_F(RingModulatorTest, WaveformSetsSidebandHarmonics)
{
    auto const tone = ToneSpec{.FrequencyA=250.0, .FrequencyB=0.0, .Amplitude=0.4f};
    auto const makeSpec = [](ALint waveform) {
        return RingModSpec{.Waveform=waveform, .CarrierFrequency=1000.0f,
            .HighPassCutoff=100.0f};
    };

    auto const sine = RenderTone(mDevice, tone, makeSpec(AL_RING_MODULATOR_SINUSOID));
    auto const saw = RenderTone(mDevice, tone, makeSpec(AL_RING_MODULATOR_SAWTOOTH));
    auto const square = RenderTone(mDevice, tone, makeSpec(AL_RING_MODULATOR_SQUARE));
    ASSERT_FALSE(sine.empty());
    ASSERT_FALSE(saw.empty());
    ASSERT_FALSE(square.empty());

    auto const sineFundamental = SidebandLevel(sine, 250.0, 1000.0, 1);
    ASSERT_GT(sineFundamental, 0.1);

    /* Sawtooth: harmonics 1, 2, 3, ... with a 1/n amplitude series. */
    auto const saw1 = SidebandLevel(saw, 250.0, 1000.0, 1);
    auto const saw2 = SidebandLevel(saw, 250.0, 1000.0, 2);
    auto const saw3 = SidebandLevel(saw, 250.0, 1000.0, 3);
    auto const saw4 = SidebandLevel(saw, 250.0, 1000.0, 4);
    ASSERT_GT(saw1, 0.05);
    EXPECT_NEAR(saw2/saw1, 1.0/2.0, 0.05);
    EXPECT_NEAR(saw3/saw1, 1.0/3.0, 0.03);
    EXPECT_NEAR(saw4/saw1, 1.0/4.0, 0.03);
    /* A sawtooth's fundamental is 2/pi of a full-scale sine's. */
    EXPECT_NEAR(saw1/sineFundamental, 2.0/Pi, 0.08*2.0/Pi);

    /* Square: odd harmonics 1, 3, 5, ... with a 1/n amplitude series, and no
     * even harmonics. */
    auto const square1 = SidebandLevel(square, 250.0, 1000.0, 1);
    auto const square2 = SidebandLevel(square, 250.0, 1000.0, 2);
    auto const square3 = SidebandLevel(square, 250.0, 1000.0, 3);
    auto const square4 = SidebandLevel(square, 250.0, 1000.0, 4);
    auto const square5 = SidebandLevel(square, 250.0, 1000.0, 5);
    ASSERT_GT(square1, 0.1);
    EXPECT_LT(square2/square1, 0.02);
    EXPECT_LT(square4/square1, 0.02);
    EXPECT_NEAR(square3/square1, 1.0/3.0, 0.03);
    EXPECT_NEAR(square5/square1, 1.0/5.0, 0.02);
    /* A square's fundamental is 2/pi of a full-scale sine's (2*2/pi). */
    EXPECT_NEAR(square1/sineFundamental, 4.0/Pi, 0.08*4.0/Pi);
}


/**
 * A two-tone input (250 Hz and 3000 Hz) through a 2000 Hz sinusoid carrier
 * has sidebands at 1750/2250 Hz (from the low tone) and 1000/5000 Hz (from
 * the high tone). Raising the modulator's input high-pass cutoff must lower
 * the low-tone sidebands while leaving the high-tone sidebands, and must not
 * move any of the lines.
 */
TEST_F(RingModulatorTest, HighPassAttenuatesLowToneWithoutShiftingLines)
{
    auto const tone = ToneSpec{.FrequencyA=250.0, .FrequencyB=3000.0, .Amplitude=0.4f};
    auto const makeSpec = [](float cutoff) {
        return RingModSpec{.Waveform=AL_RING_MODULATOR_SINUSOID,
            .CarrierFrequency=2000.0f, .HighPassCutoff=cutoff};
    };

    auto const open = RenderTone(mDevice, tone, makeSpec(100.0f));
    auto const filtered = RenderTone(mDevice, tone, makeSpec(800.0f));
    ASSERT_FALSE(open.empty());
    ASSERT_FALSE(filtered.empty());

    /* Dry input tones must be muted. */
    EXPECT_LT(MagnitudeAt(open, 250.0), SilenceThreshold);
    EXPECT_LT(MagnitudeAt(open, 3000.0), SilenceThreshold);

    /* Before filtering, both input tones have comparable sideband levels. */
    auto const lowOpen = PairLevel(open, 1750.0, 2250.0);
    auto const highOpen = PairLevel(open, 1000.0, 5000.0);
    ASSERT_GT(lowOpen, 0.05);
    ASSERT_GT(highOpen, 0.05);
    EXPECT_NEAR(lowOpen/highOpen, 1.0, 0.4);

    auto const lowFiltered = PairLevel(filtered, 1750.0, 2250.0);
    auto const highFiltered = PairLevel(filtered, 1000.0, 5000.0);

    /* The low tone is suppressed by at least ~18dB... */
    EXPECT_LT(lowFiltered, lowOpen/8.0);
    EXPECT_LT(lowFiltered/highFiltered, 0.15);

    /* ...while the high tone's level is essentially unchanged. */
    EXPECT_GT(highFiltered, highOpen*0.9);
    EXPECT_LT(highFiltered, highOpen*1.2);

    /* The low-tone lines still exist at their original positions (a level
     * change, not a move), and no new sidebands were introduced. */
    EXPECT_GT(MagnitudeAt(filtered, 1750.0), SilenceThreshold);
    EXPECT_GT(MagnitudeAt(filtered, 2250.0), SilenceThreshold);
    EXPECT_LT(MagnitudeAt(filtered, 1750.0), lowOpen*0.2);
    EXPECT_LT(MagnitudeAt(filtered, 2250.0), lowOpen*0.2);
    EXPECT_LT(MagnitudeAt(filtered, 2750.0), SilenceThreshold);
    EXPECT_LT(MagnitudeAt(filtered, 3250.0), SilenceThreshold);
}


/**
 * With the low input tone already suppressed (high-pass at 800 Hz), retuning
 * the carrier must move the remaining spectral lines. The high tone's
 * sidebands move from 1000/5000 Hz (fc=2000) to 6000 Hz (fc=3000), and the
 * attenuated low tone's sidebands move from 1750/2250 Hz to 2750/3250 Hz,
 * while keeping their levels. This distinguishes a carrier-induced line shift
 * from the level-only change in the previous test.
 */
TEST_F(RingModulatorTest, CarrierTuningMovesSpectralLines)
{
    auto const tone = ToneSpec{.FrequencyA=250.0, .FrequencyB=3000.0, .Amplitude=0.4f};
    auto const makeSpec = [](float carrier) {
        return RingModSpec{.Waveform=AL_RING_MODULATOR_SINUSOID,
            .CarrierFrequency=carrier, .HighPassCutoff=800.0f};
    };

    auto const at2kHz = RenderTone(mDevice, tone, makeSpec(2000.0f));
    auto const at3kHz = RenderTone(mDevice, tone, makeSpec(3000.0f));
    ASSERT_FALSE(at2kHz.empty());
    ASSERT_FALSE(at3kHz.empty());

    /* fc=2000: the high tone produces 1000/5000 Hz, the low tone 1750/2250 Hz. */
    EXPECT_GT(MagnitudeAt(at2kHz, 1000.0), 0.1);
    EXPECT_GT(MagnitudeAt(at2kHz, 5000.0), 0.1);
    EXPECT_GT(MagnitudeAt(at2kHz, 1750.0), SilenceThreshold);
    EXPECT_GT(MagnitudeAt(at2kHz, 2250.0), SilenceThreshold);
    EXPECT_LT(MagnitudeAt(at2kHz, 2750.0), SilenceThreshold);
    EXPECT_LT(MagnitudeAt(at2kHz, 3250.0), SilenceThreshold);
    EXPECT_LT(MagnitudeAt(at2kHz, 6000.0), SilenceThreshold);

    /* fc=3000: the high tone now produces 6000 Hz (and DC), the low tone
     * 2750/3250 Hz. */
    EXPECT_GT(MagnitudeAt(at3kHz, 6000.0), 0.1);
    EXPECT_GT(MagnitudeAt(at3kHz, 2750.0), SilenceThreshold);
    EXPECT_GT(MagnitudeAt(at3kHz, 3250.0), SilenceThreshold);
    EXPECT_LT(MagnitudeAt(at3kHz, 1000.0), SilenceThreshold);
    EXPECT_LT(MagnitudeAt(at3kHz, 5000.0), SilenceThreshold);
    EXPECT_LT(MagnitudeAt(at3kHz, 1750.0), SilenceThreshold);
    EXPECT_LT(MagnitudeAt(at3kHz, 2250.0), SilenceThreshold);

    /* The strong line moved from 5000 Hz to 6000 Hz at the same level. */
    EXPECT_NEAR(MagnitudeAt(at3kHz, 6000.0), MagnitudeAt(at2kHz, 5000.0),
        0.15*MagnitudeAt(at2kHz, 5000.0));

    /* The attenuated low-tone pair moved likewise, keeping its level. */
    auto const lowAt2k = PairLevel(at2kHz, 1750.0, 2250.0);
    auto const lowAt3k = PairLevel(at3kHz, 2750.0, 3250.0);
    ASSERT_GT(lowAt2k, SilenceThreshold);
    EXPECT_NEAR(lowAt3k, lowAt2k, 0.15*lowAt2k);
}
