/* Integration tests for the wet output of the convolution reverb.
 *
 * The wet signal is the linear convolution of the source signal with the room
 * impulse response stored on the effect slot. The tests drive the public API
 * only: a SOFT_loopback device rendered with alcRenderSamplesSOFT, a source
 * whose direct path is muted by a zero-gain low-pass filter, and the source's
 * auxiliary send feeding a convolution effect slot.
 *
 * The checks cover:
 *  - each echo lands on the sample position implied by the response,
 *  - the response's polarity and amplitude are preserved,
 *  - the tail keeps sounding after the source has stopped, and ends where the
 *    linear convolution ends,
 *  - the number of frames taken per render callback does not change the wet
 *    content or the end position of the tail.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <string>
#include <vector>

#ifndef AL_ALEXT_PROTOTYPES
#define AL_ALEXT_PROTOTYPES
#endif
#include <AL/al.h>
#include <AL/alc.h>
#include <AL/alext.h>
#include <AL/efx.h>

#ifndef AL_EFFECT_CONVOLUTION_SOFT
#define AL_EFFECT_CONVOLUTION_SOFT 0xA000
#endif

namespace {

constexpr auto kSampleRate = ALsizei{44100};

/* When an effect slot becomes active, the wet mix ramps its gain up from zero
 * over the first render block. Real engines create the reverb up front, so
 * render some silence before starting a source and let that ramp settle. This
 * also keeps the measured output independent of the render callback size.
 */
constexpr auto kPrimeFrames = std::size_t{1024};

/* Samples at or below this are treated as silence. */
constexpr auto kSilenceThreshold = 1.0e-6f;

/* Tolerance when comparing against the analytic linear convolution. The
 * overlap-add convolution sums float products, so a small error is expected.
 */
constexpr auto kConvolutionTolerance = 1.0e-5f;

/* Tolerance when comparing runs made with different render callback sizes. A
 * correct implementation produces the same content regardless of how the
 * frames are retrieved, so this only absorbs float noise.
 */
constexpr auto kChunkTolerance = 1.0e-6f;

struct Tap {
    std::size_t offset;
    float amplitude;
};

/* A response with taps straddling the 128/256 sample FFT segment boundaries,
 * and with alternating polarity so a sign error is caught.
 */
constexpr auto kResponseSize = std::size_t{400};
constexpr auto kResponseTaps = std::array{
    Tap{  0,  0.5f     },
    Tap{  1, -0.25f    },
    Tap{  5,  0.125f   },
    Tap{ 17, -0.0625f  },
    Tap{ 63,  0.375f   },
    Tap{100, -0.28125f },
    Tap{127,  0.21875f },
    Tap{128,  0.15625f },
    Tap{129, -0.09375f },
    Tap{191,  0.1875f  },
    Tap{255, -0.234375f},
    Tap{256,  0.078125f},
    Tap{300, -0.046875f},
    Tap{399,  0.0234375f},
};

constexpr auto kInputSize = std::size_t{256};

std::vector<float> MakeMonoSignal(std::initializer_list<Tap> taps, std::size_t size = kInputSize)
{
    auto signal = std::vector<float>(size, 0.0f);
    for(auto const &tap : taps)
    {
        if(tap.offset < size)
            signal[tap.offset] = tap.amplitude;
    }
    return signal;
}

std::vector<float> MakeMonoSignal(std::span<const Tap> taps, std::size_t size = kInputSize)
{
    auto signal = std::vector<float>(size, 0.0f);
    for(auto const &tap : taps)
    {
        if(tap.offset < size)
            signal[tap.offset] = tap.amplitude;
    }
    return signal;
}

std::vector<float> MakeResponse()
{
    auto response = std::vector<float>(kResponseSize, 0.0f);
    for(auto const &tap : kResponseTaps)
        response[tap.offset] = tap.amplitude;
    return response;
}

/* Analytic linear convolution as the reference, accumulated in double. */
std::vector<double> LinearConvolution(std::span<const float> input,
    std::span<const float> response)
{
    if(input.empty() || response.empty())
        return {};

    auto result = std::vector<double>(input.size() + response.size() - 1, 0.0);
    for(auto i = std::size_t{};i < input.size();++i)
    {
        const auto sample = static_cast<double>(input[i]);
        if(sample == 0.0) continue;
        for(auto k = std::size_t{};k < response.size();++k)
            result[i+k] += sample * static_cast<double>(response[k]);
    }
    return result;
}

struct Mismatch {
    std::size_t index{0};
    double actual{0.0};
    double expected{0.0};
    double error{0.0};
};

/* Finds the worst deviation from the expected signal. Samples past the end of
 * the expected convolution must be silent.
 */
Mismatch FindWorstMismatch(std::span<const float> actual,
    std::span<const double> expected)
{
    auto worst = Mismatch{};
    for(auto i = std::size_t{};i < actual.size();++i)
    {
        const auto want = (i < expected.size()) ? expected[i] : 0.0;
        const auto err = std::abs(static_cast<double>(actual[i]) - want);
        if(err > worst.error)
            worst = Mismatch{i, static_cast<double>(actual[i]), want, err};
    }
    return worst;
}

void ExpectMatchesLinearConvolution(std::span<const float> actual,
    std::span<const double> expected, double tolerance = kConvolutionTolerance)
{
    const auto worst = FindWorstMismatch(actual, expected);
    EXPECT_LE(worst.error, tolerance)
        << "worst sample " << worst.index << ": got " << worst.actual
        << ", expected " << worst.expected;
}

/* Returns the last sample whose magnitude exceeds the threshold, or the size
 * of the span if it is entirely silent.
 */
std::size_t LastSignificantSample(std::span<const float> samples, float threshold)
{
    for(auto n = samples.size();n-- > 0;)
    {
        if(std::abs(samples[n]) > threshold)
            return n;
    }
    return samples.size();
}

std::size_t LastSignificantSample(std::span<const double> samples, double threshold)
{
    for(auto n = samples.size();n-- > 0;)
    {
        if(std::abs(samples[n]) > threshold)
            return n;
    }
    return samples.size();
}

/* Returns the first sample that differs by more than the tolerance, or the
 * size of the shorter input when the spans agree.
 */
std::size_t FindFirstMismatch(std::span<const float> lhs, std::span<const float> rhs,
    double tolerance)
{
    const auto count = std::min(lhs.size(), rhs.size());
    for(auto i = std::size_t{};i < count;++i)
    {
        if(std::abs(static_cast<double>(lhs[i]) - static_cast<double>(rhs[i])) > tolerance)
            return i;
    }
    return (lhs.size() == rhs.size()) ? lhs.size() : count;
}

/* Owns a source / filter / effect slot / convolution effect configured so the
 * only audible path is the effect slot's wet output.
 */
class WetPath {
public:
    WetPath(ALCdevice *device, std::span<const float> input,
        std::span<const float> response) { Build(device, input, response); }
    ~WetPath() { Reset(); }

    WetPath(const WetPath&) = delete;
    auto operator=(const WetPath&) -> WetPath& = delete;

    [[nodiscard]] auto Valid() const noexcept -> bool { return mValid; }
    [[nodiscard]] auto Error() const noexcept -> const std::string& { return mError; }

    void Play() noexcept { alSourcePlay(mSource); }

    /* Renders into `out`, taking `chunks` samples per callback in turn. Returns
     * the frame position (exclusive) at which the source was first observed
     * stopped, or out.size() if it never stopped during the render.
     */
    auto Render(std::span<float> out, std::span<const std::size_t> chunks) -> std::size_t
    {
        EXPECT_NE(alcGetCurrentContext(), nullptr);

        auto firstStopped = out.size();
        auto done = std::size_t{};
        auto chunkIndex = std::size_t{};
        while(done < out.size())
        {
            if(chunks.empty())
                return firstStopped;

            auto todo = chunks[chunkIndex % chunks.size()];
            ++chunkIndex;
            todo = std::min(todo, out.size() - done);
            if(todo == 0)
                todo = 1;

            alcRenderSamplesSOFT(mDevice, out.data() + done,
                static_cast<ALCsizei>(todo));
            done += todo;

            if(firstStopped == out.size())
            {
                auto state = ALenum{};
                alGetSourcei(mSource, AL_SOURCE_STATE, &state);
                if(state != AL_PLAYING)
                    firstStopped = done;
            }
        }
        return firstStopped;
    }

    auto Render(std::span<float> out, std::size_t chunk) -> std::size_t
    {
        return Render(out, std::span{&chunk, 1});
    }

    auto RenderAll(std::size_t totalFrames, std::size_t chunk,
        std::size_t *firstStopped = nullptr) -> std::vector<float>
    {
        auto out = std::vector<float>(totalFrames);
        auto const stopped = Render(out, chunk);
        if(firstStopped) *firstStopped = stopped;
        return out;
    }

    auto RenderAll(std::size_t totalFrames, std::span<const std::size_t> chunks,
        std::size_t *firstStopped = nullptr) -> std::vector<float>
    {
        auto out = std::vector<float>(totalFrames);
        auto const stopped = Render(out, chunks);
        if(firstStopped) *firstStopped = stopped;
        return out;
    }

private:
    void Build(ALCdevice *device, std::span<const float> input,
        std::span<const float> response)
    {
        mDevice = device;
        ClearAlErrors();
        if(!mDevice || input.empty() || response.empty())
        {
            mError = "Invalid device or empty input/response";
            Reset();
            return;
        }

        alGenBuffers(1, &mInputBuffer);
        alBufferData(mInputBuffer, AL_FORMAT_MONO_FLOAT32, input.data(),
            static_cast<ALsizei>(input.size()*sizeof(float)), kSampleRate);
        if(!Step("source buffer")) { Reset(); return; }

        alGenBuffers(1, &mResponseBuffer);
        alBufferData(mResponseBuffer, AL_FORMAT_MONO_FLOAT32, response.data(),
            static_cast<ALsizei>(response.size()*sizeof(float)), kSampleRate);
        if(!Step("response buffer")) { Reset(); return; }

        alGenSources(1, &mSource);
        alSourcei(mSource, AL_BUFFER, static_cast<ALint>(mInputBuffer));
        if(!Step("source")) { Reset(); return; }

        /* Mute the direct path so the rendered output is the wet mix alone. */
        alGenFilters(1, &mFilter);
        alFilteri(mFilter, AL_FILTER_TYPE, AL_FILTER_LOWPASS);
        alFilterf(mFilter, AL_LOWPASS_GAIN, 0.0f);
        alSourcei(mSource, AL_DIRECT_FILTER, static_cast<ALint>(mFilter));
        if(!Step("direct filter")) { Reset(); return; }

        alGenAuxiliaryEffectSlots(1, &mSlot);
        if(!Step("effect slot")) { Reset(); return; }

        alGenEffects(1, &mEffect);
        alEffecti(mEffect, AL_EFFECT_TYPE, AL_EFFECT_CONVOLUTION_SOFT);
        if(!Step("convolution effect")) { Reset(); return; }

        /* The response buffer on the slot is the room impulse response. */
        alAuxiliaryEffectSloti(mSlot, AL_BUFFER, static_cast<ALint>(mResponseBuffer));
        alAuxiliaryEffectSlotf(mSlot, AL_EFFECTSLOT_GAIN, 1.0f);
        alAuxiliaryEffectSloti(mSlot, AL_EFFECTSLOT_EFFECT, static_cast<ALint>(mEffect));
        if(!Step("slot configuration")) { Reset(); return; }

        alSource3i(mSource, AL_AUXILIARY_SEND_FILTER, static_cast<ALint>(mSlot), 0,
            AL_FILTER_NULL);
        if(!Step("auxiliary send")) { Reset(); return; }

        /* Settle the effect slot's output gain before measuring. */
        auto priming = std::array<float, kPrimeFrames>{};
        alcRenderSamplesSOFT(mDevice, priming.data(),
            static_cast<ALCsizei>(priming.size()));
        if(!Step("priming")) { Reset(); return; }

        mValid = true;
    }

    void Reset()
    {
        if(mSource) alSourceStop(mSource);
        if(mSource) alDeleteSources(1, &mSource);
        if(mFilter) alDeleteFilters(1, &mFilter);
        if(mSlot) alDeleteAuxiliaryEffectSlots(1, &mSlot);
        if(mEffect) alDeleteEffects(1, &mEffect);
        if(mInputBuffer) alDeleteBuffers(1, &mInputBuffer);
        if(mResponseBuffer) alDeleteBuffers(1, &mResponseBuffer);

        mSource = 0;
        mFilter = 0;
        mSlot = 0;
        mEffect = 0;
        mInputBuffer = 0;
        mResponseBuffer = 0;
        mValid = false;
    }

    [[nodiscard]] auto Step(const char *what) -> bool
    {
        if(const auto err = alGetError(); err != AL_NO_ERROR)
        {
            mError = std::string{what} + " failed with AL error " + std::to_string(err);
            return false;
        }
        return true;
    }

    static void ClearAlErrors() noexcept
    {
        while(alGetError() != AL_NO_ERROR) { }
    }

    ALCdevice *mDevice{nullptr};
    ALuint mSource{0};
    ALuint mInputBuffer{0};
    ALuint mResponseBuffer{0};
    ALuint mSlot{0};
    ALuint mEffect{0};
    ALuint mFilter{0};
    std::string mError;
    bool mValid{false};
};


class ConvolutionWetTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        /* A mono floating-point loopback makes the wet output observable. */
        mDevice = alcLoopbackOpenDeviceSOFT(nullptr);
        ASSERT_NE(mDevice, nullptr) << "Failed to open a SOFT_loopback device";

        const auto attrs = std::array{
            ALC_FORMAT_CHANNELS_SOFT, ALC_MONO_SOFT,
            ALC_FORMAT_TYPE_SOFT, ALC_FLOAT_SOFT,
            ALC_FREQUENCY, kSampleRate,
            ALC_MAX_AUXILIARY_SENDS, 1,
            ALC_OUTPUT_LIMITER_SOFT, ALC_FALSE,
            0};
        mContext = alcCreateContext(mDevice, attrs.data());
        ASSERT_NE(mContext, nullptr) << "Failed to create a loopback context";
        ASSERT_EQ(alcGetError(mDevice), ALC_NO_ERROR);

        ASSERT_EQ(alcMakeContextCurrent(mContext), ALC_TRUE);

        /* Skip the context entirely if the convolution effect isn't available;
         * a missing extension is a build issue, not a wet-output regression.
         */
        if(!alIsExtensionPresent("AL_SOFTX_convolution_effect"))
            GTEST_SKIP() << "AL_SOFTX_convolution_effect is not available";
    }

    void TearDown() override
    {
        alcMakeContextCurrent(nullptr);
        if(mContext) alcDestroyContext(mContext);
        if(mDevice) alcCloseDevice(mDevice);
    }

    ALCdevice *mDevice{nullptr};
    ALCcontext *mContext{nullptr};
};

} // namespace


/* A small set of input impulses should produce one echo per response tap for
 * each impulse, at that impulse's position plus the tap's offset, with the
 * tap's sign and magnitude, and silence everywhere else.
 */
TEST_F(ConvolutionWetTest, ImpulseEchoesKeepPositionPolarityAndAmplitude)
{
    constexpr auto impulses = std::array{Tap{0, 0.75f}, Tap{50, -0.5f}};
    const auto input = MakeMonoSignal({impulses.begin(), impulses.end()});
    const auto response = MakeResponse();
    const auto expected = LinearConvolution(input, response);

    auto path = WetPath{mDevice, input, response};
    ASSERT_TRUE(path.Valid()) << path.Error();

    path.Play();
    const auto total = std::size_t{1024};
    const auto output = path.RenderAll(total, 128);
    ASSERT_EQ(output.size(), total);

    /* Full linear convolution, including the segment boundary taps. */
    ExpectMatchesLinearConvolution(output, expected);

    /* Explicit per-echo checks for a useful failure message. Mark every sample
     * an echo should land on so the rest can be checked for silence.
     */
    auto echoSum = std::vector<double>(total, 0.0);
    auto isEcho = std::vector<bool>(total, false);
    for(auto const &impulse : impulses)
    {
        for(auto const &tap : kResponseTaps)
        {
            const auto index = impulse.offset + tap.offset;
            ASSERT_LT(index, total);
            isEcho[index] = true;
            echoSum[index] += static_cast<double>(impulse.amplitude)
                * static_cast<double>(tap.amplitude);
        }
    }

    for(auto n = std::size_t{};n < total;++n)
    {
        if(!isEcho[n]) continue;
        EXPECT_NEAR(echoSum[n], expected[n], 1.0e-12)
            << "echoes overlap unexpectedly at sample " << n;
        EXPECT_NEAR(output[n], echoSum[n], kConvolutionTolerance)
            << "echo at sample " << n << " does not keep its position/amplitude/sign";
    }

    /* No smearing between the echoes. */
    for(auto n = std::size_t{};n < total;++n)
    {
        if(!isEcho[n])
            EXPECT_NEAR(output[n], 0.0f, kSilenceThreshold) << "unexpected echo at sample " << n;
    }
}


/* The whole wet output must equal the analytic linear convolution of the input
 * and the response.
 */
TEST_F(ConvolutionWetTest, WetOutputEqualsLinearConvolution)
{
    const auto input = MakeMonoSignal({{0, 0.70f}, {100, -0.45f}, {200, 0.30f}});
    const auto response = MakeResponse();
    const auto expected = LinearConvolution(input, response);

    auto path = WetPath{mDevice, input, response};
    ASSERT_TRUE(path.Valid()) << path.Error();

    path.Play();
    const auto total = std::size_t{2048};
    const auto output = path.RenderAll(total, 96);

    ExpectMatchesLinearConvolution(output, expected);

    /* The response ends with the last non-silent convolution sample. */
    EXPECT_EQ(LastSignificantSample(output, kSilenceThreshold),
        LastSignificantSample(expected, static_cast<double>(kSilenceThreshold)));
}


/* After the source stops, the wet path must keep returning the remaining tail
 * of the convolution, ending exactly where the linear convolution ends.
 */
TEST_F(ConvolutionWetTest, TailOutlivesTheStoppedSource)
{
    const auto input = MakeMonoSignal({{0, 0.70f}, {100, -0.45f}, {200, 0.30f}});
    const auto response = MakeResponse();
    const auto expected = LinearConvolution(input, response);
    const auto tailEnd = LastSignificantSample(expected,
        static_cast<double>(kSilenceThreshold));

    auto path = WetPath{mDevice, input, response};
    ASSERT_TRUE(path.Valid()) << path.Error();

    path.Play();
    const auto total = std::size_t{2048};
    auto firstStopped = std::size_t{};
    const auto output = path.RenderAll(total, std::size_t{64}, &firstStopped);

    /* The source must have stopped while the wet tail was still sounding. */
    ASSERT_LT(firstStopped, total) << "Source never reported stopped";
    ASSERT_LE(firstStopped, tailEnd) << "Tail ended before the source was seen stopped";

    /* There is real tail content after the stop was observed. */
    auto peakAfterStop = 0.0f;
    for(auto n = firstStopped;n <= tailEnd;++n)
        peakAfterStop = std::max(peakAfterStop, std::abs(output[n]));
    EXPECT_GT(peakAfterStop, 0.01f) << "No wet tail after the source stopped";

    /* The tail ends at the convolution's last sample and then goes silent. */
    EXPECT_EQ(LastSignificantSample(output, kSilenceThreshold), tailEnd);
    for(auto n = tailEnd + 1;n < total;++n)
        EXPECT_NEAR(output[n], 0.0f, kSilenceThreshold) << "output after the tail at " << n;

    /* The post-stop portion still matches the analytic convolution. */
    ExpectMatchesLinearConvolution(output, expected);
}


/* How many frames the render callback retrieves must not change the wet
 * content or the end position of the tail.
 */
TEST_F(ConvolutionWetTest, RenderChunkSizeDoesNotAlterTheWetOutput)
{
    const auto input = MakeMonoSignal({{0, 0.70f}, {100, -0.45f}, {200, 0.30f}});
    const auto response = MakeResponse();
    const auto expected = LinearConvolution(input, response);
    const auto total = std::size_t{2048};
    const auto tailEnd = LastSignificantSample(expected,
        static_cast<double>(kSilenceThreshold));

    /* A reference rendering, then the same scenario with a variety of callback
     * sizes, including ones that straddle the internal 128-sample segments and
     * an irregular sequence.
     */
    auto reference = std::vector<float>{};
    const auto chunkSizes = std::array{
        std::size_t{1}, std::size_t{3}, std::size_t{7}, std::size_t{64},
        std::size_t{127}, std::size_t{128}, std::size_t{129}, std::size_t{255},
        std::size_t{256}, std::size_t{257}, std::size_t{511}, std::size_t{1024}};
    const auto irregular = std::array{std::size_t{13}, std::size_t{200}, std::size_t{7},
        std::size_t{1}, std::size_t{500}, std::size_t{32}, std::size_t{64}};

    for(auto i = std::size_t{};i <= chunkSizes.size();++i)
    {
        auto path = WetPath{mDevice, input, response};
        ASSERT_TRUE(path.Valid()) << path.Error();
        path.Play();

        auto output = std::vector<float>{};
        if(i < chunkSizes.size())
            output = path.RenderAll(total, chunkSizes[i]);
        else
            output = path.RenderAll(total, irregular);

        /* Each run matches the analytic convolution. */
        ExpectMatchesLinearConvolution(output, expected);
        EXPECT_EQ(LastSignificantSample(output, kSilenceThreshold), tailEnd);

        if(i == 0)
        {
            reference = std::move(output);
            continue;
        }

        /* Content and end position are unchanged by the callback size. */
        const auto mismatch = FindFirstMismatch(output, reference, kChunkTolerance);
        EXPECT_EQ(mismatch, reference.size())
            << "render chunk " << (i < chunkSizes.size() ? chunkSizes[i] : 0)
            << " differs at sample " << mismatch
            << " (got " << (mismatch < output.size() ? output[mismatch] : 0.0f)
            << ", expected " << (mismatch < reference.size() ? reference[mismatch] : 0.0f)
            << ')';
    }
}
