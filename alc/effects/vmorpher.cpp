/**
 * This file is part of the OpenAL Soft cross platform audio library
 *
 * Copyright (C) 2019 by Anis A. Hireche
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * * Redistributions of source code must retain the above copyright notice,
 *   this list of conditions and the following disclaimer.
 *
 * * Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 *
 * * Neither the name of Spherical-Harmonic-Transform nor the names of its
 *   contributors may be used to endorse or promote products derived from
 *   this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#include "config.h"

#include <cstdint>
#include <span>

#include "alc/effects/base.h"
#include "core/ambidefs.h"
#include "core/bufferline.h"
#include "core/mixer.h"
#include "core/mixparams.hpp"
#include "intrusive_ptr.h"

#if HAVE_CXXMODULES
import common.std;

import core.context;
import core.device;
import core.effects.base;
import core.effectslot;
import numeric;
import zudl;

#else

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <numbers>
#include <ranges>
#include <variant>

#include "core/context.h"
#include "core/device.h"
#include "core/effects/base.hpp"
#include "core/effectslot.h"
#include "numeric.hpp"
#include "zudl.hpp"
#endif

struct BufferStorage;

namespace {

constexpr auto MaxUpdateSamples = 256_uz;
constexpr auto NumFormants = 4_uz;
constexpr auto RcpQFactor = 1.0f / 5.0f;
enum : std::size_t {
    VowelAIndex,
    VowelBIndex,
    NumFilters
};

constexpr auto WaveformFracBits = 24_uz;
constexpr auto WaveformFracOne = 1_uz << WaveformFracBits;
constexpr auto WaveformFracMask = WaveformFracOne - 1;

inline auto Sin(unsigned const index) noexcept NONBLOCKING -> float
{
    constexpr auto scale = std::numbers::pi_v<float>*2.0f / float{WaveformFracOne};
    return std::sin(static_cast<float>(index) * scale)*0.5f + 0.5f;
}

inline auto Saw(unsigned const index) noexcept NONBLOCKING -> float
{ return static_cast<float>(index) / float{WaveformFracOne}; }

inline auto Triangle(unsigned const index) noexcept NONBLOCKING -> float
{ return std::fabs(static_cast<float>(index)*(2.0f/WaveformFracOne) - 1.0f); }

inline auto Half(unsigned) noexcept NONBLOCKING -> float { return 0.5f; }

template<float(&func)(unsigned) noexcept NONBLOCKING>
void Oscillate(std::span<float> const dst, unsigned index, unsigned const step) noexcept
    NONBLOCKING
{
    std::ranges::generate(dst, [&index,step]
    {
        index += step;
        index &= WaveformFracMask;
        return func(index);
    });
}

struct FormantFilter {
    float mCoeff{0.0f};
    float mGain{1.0f};
    /* Normalized resonance frequency (f0/sampleRate), retained so a running
     * transition can snapshot and re-blend the exact frequency without an
     * atan(tan()) round-trip.
     */
    float mF0Norm{0.0f};
    float mS1{0.0f};
    float mS2{0.0f};

    FormantFilter() = default;
    FormantFilter(float f0norm, float gain)
      : mCoeff{std::tan(std::numbers::pi_v<float> * f0norm)}, mGain{gain}, mF0Norm{f0norm}
    { }

    /* Replaces the filter's frequency response while keeping its internal
     * state, so an in-place morph of the coefficients doesn't reset the
     * resonance and cause a click.
     */
    void setCoefficients(float f0norm, float gain) noexcept
    {
        mF0Norm = f0norm;
        mCoeff = std::tan(std::numbers::pi_v<float> * f0norm);
        mGain = gain;
    }

    void process(const float *samplesIn, float *samplesOut, const size_t numInput) noexcept
    {
        /* A state variable filter from a topology-preserving transform.
         * Based on a talk given by Ivan Cohen: https://www.youtube.com/watch?v=esjHXGPyrhg
         */
        const auto g = mCoeff;
        const auto gain = mGain;
        const auto h = 1.0f / (1.0f + (g*RcpQFactor) + (g*g));
        const auto coeff = RcpQFactor + g;
        auto s1 = mS1;
        auto s2 = mS2;

        const auto input = std::span{samplesIn, numInput};
        const auto output = std::span{samplesOut, numInput};
        std::ranges::transform(input, output, output.begin(),
            [g,gain,h,coeff,&s1,&s2](const float in, const float out) noexcept -> float
        {
            const auto H = (in - coeff*s1 - s2)*h;
            const auto B = g*H + s1;
            const auto L = g*B + s2;

            s1 = g*H + B;
            s2 = g*B + L;

            /* Apply peak and accumulate samples. */
            return out + B*gain;
        });
        mS1 = s1;
        mS2 = s2;
    }

    void clear() noexcept
    {
        mS1 = 0.0f;
        mS2 = 0.0f;
    }
};


struct VmorpherState final : EffectState {
    /* Per-channel formant cross-fade state for
     * AL_SOFT_vocal_morpher_transition.
     *
     * When a transition is active, mStart holds the formant distribution
     * heard at the moment the transition began (including the distribution of
     * a transition that was re-triggered partway through), mTarget holds the
     * distribution of the new phoneme pair, and mRemaining counts the samples
     * until the new pair is fully reached. The running filters interpolate
     * their coefficients in place, keeping their internal states, while the
     * LFO keeps modulating so the A/B rhythm is never interrupted.
     */
    struct FormantParams {
        float mF0Norm{};
        float mGain{};
    };
    struct Transition {
        std::array<std::array<FormantParams,NumFormants>,NumFilters> mStart{};
        std::array<std::array<FormantParams,NumFormants>,NumFilters> mTarget{};
        std::size_t mRemaining{0};
        std::size_t mDuration{1};
    };

    struct OutParams {
        unsigned mTargetChannel{InvalidChannelIndex};

        /* Effect parameters */
        std::array<std::array<FormantFilter,NumFormants>,NumFilters> mFormants;

        /* The phoneme pair the active filter bank currently corresponds to.
         * Used to tell whether an incoming property update actually changes
         * the pair being morphed.
         */
        std::pair<VMorpherPhenome,VMorpherPhenome> mCurrentPair{};

        Transition mTransition;

        /* Effect gains for each channel */
        float mCurrentGain{};
        float mTargetGain{};
    };
    std::array<OutParams,MaxAmbiChannels> mChans;

    void (*mGetSamples)(std::span<float> dst, unsigned index, unsigned step) noexcept NONBLOCKING{};

    unsigned mIndex{0};
    unsigned mStep{1};

    /* Effects buffers */
    alignas(16) std::array<float,MaxUpdateSamples> mSampleBufferA{};
    alignas(16) std::array<float,MaxUpdateSamples> mSampleBufferB{};
    alignas(16) std::array<float,MaxUpdateSamples> mLfo{};

    void deviceUpdate(const DeviceBase *device, const BufferStorage *buffer) override;
    void update(const ContextBase *context, const EffectSlotBase *slot, const EffectProps *props,
        EffectTarget target) noexcept NONBLOCKING override;
    void process(size_t samplesToDo, std::span<const FloatBufferLine> samplesIn,
        std::span<FloatBufferLine> samplesOut) noexcept override;

    static std::array<FormantFilter,NumFormants> getFiltersByPhoneme(VMorpherPhenome phoneme,
        float frequency, float pitch) noexcept;
};

std::array<FormantFilter,NumFormants> VmorpherState::getFiltersByPhoneme(VMorpherPhenome phoneme,
    float frequency, float pitch) noexcept
{
    /* Using soprano formant set of values to
     * better match mid-range frequency space.
     *
     * See: https://www.classes.cs.uchicago.edu/archive/1999/spring/CS295/Computing_Resources/Csound/CsManual3.48b1.HTML/Appendices/table3.html
     */
    switch(phoneme)
    {
    case VMorpherPhenome::A:
        return {{
            {( 800 * pitch) / frequency, 1.000000f}, /* std::pow(10.0f,   0 / 20.0f); */
            {(1150 * pitch) / frequency, 0.501187f}, /* std::pow(10.0f,  -6 / 20.0f); */
            {(2900 * pitch) / frequency, 0.025118f}, /* std::pow(10.0f, -32 / 20.0f); */
            {(3900 * pitch) / frequency, 0.100000f}  /* std::pow(10.0f, -20 / 20.0f); */
        }};
    case VMorpherPhenome::E:
        return {{
            {( 350 * pitch) / frequency, 1.000000f}, /* std::pow(10.0f,   0 / 20.0f); */
            {(2000 * pitch) / frequency, 0.100000f}, /* std::pow(10.0f, -20 / 20.0f); */
            {(2800 * pitch) / frequency, 0.177827f}, /* std::pow(10.0f, -15 / 20.0f); */
            {(3600 * pitch) / frequency, 0.009999f}  /* std::pow(10.0f, -40 / 20.0f); */
        }};
    case VMorpherPhenome::I:
        return {{
            {( 270 * pitch) / frequency, 1.000000f}, /* std::pow(10.0f,   0 / 20.0f); */
            {(2140 * pitch) / frequency, 0.251188f}, /* std::pow(10.0f, -12 / 20.0f); */
            {(2950 * pitch) / frequency, 0.050118f}, /* std::pow(10.0f, -26 / 20.0f); */
            {(3900 * pitch) / frequency, 0.050118f}  /* std::pow(10.0f, -26 / 20.0f); */
        }};
    case VMorpherPhenome::O:
        return {{
            {( 450 * pitch) / frequency, 1.000000f}, /* std::pow(10.0f,   0 / 20.0f); */
            {( 800 * pitch) / frequency, 0.281838f}, /* std::pow(10.0f, -11 / 20.0f); */
            {(2830 * pitch) / frequency, 0.079432f}, /* std::pow(10.0f, -22 / 20.0f); */
            {(3800 * pitch) / frequency, 0.079432f}  /* std::pow(10.0f, -22 / 20.0f); */
        }};
    case VMorpherPhenome::U:
        return {{
            {( 325 * pitch) / frequency, 1.000000f}, /* std::pow(10.0f,   0 / 20.0f); */
            {( 700 * pitch) / frequency, 0.158489f}, /* std::pow(10.0f, -16 / 20.0f); */
            {(2700 * pitch) / frequency, 0.017782f}, /* std::pow(10.0f, -35 / 20.0f); */
            {(3800 * pitch) / frequency, 0.009999f}  /* std::pow(10.0f, -40 / 20.0f); */
        }};
    default:
        break;
    }
    return {};
}


void VmorpherState::deviceUpdate(const DeviceBase*, const BufferStorage*)
{
    mChans.fill(OutParams{});
}

void VmorpherState::update(const ContextBase *context, const EffectSlotBase *slot,
    const EffectProps *props_, const EffectTarget target) noexcept NONBLOCKING
{
    auto &props = IGNORE_FUNCTION_EFFECTS(std::get<VmorpherProps>(*props_));
    /* The base interface hands over a const pointer, but this object is the
     * slot's own mutable mEffectProps (see CalcEffectSlotParams), so clearing
     * the one-shot transition trigger here is safe and stays on the mixer
     * thread.
     */
    auto &mutableProps = const_cast<VmorpherProps&>(props);
    auto const &device = context->mDevice;
    const auto frequency = static_cast<float>(device.mSampleRate);
    const auto step = props.Rate / frequency;
    mStep = std::min(al::saturating_round<unsigned>(step * WaveformFracOne),
        unsigned{WaveformFracOne-1});

    if(mStep == 0)
        mGetSamples = Oscillate<Half>;
    else if(props.Waveform == VMorpherWaveform::Sinusoid)
        mGetSamples = Oscillate<Sin>;
    else if(props.Waveform == VMorpherWaveform::Triangle)
        mGetSamples = Oscillate<Triangle>;
    else /*if(props.Waveform == VMorpherWaveform::Sawtooth)*/
        mGetSamples = Oscillate<Saw>;

    const auto pitchA = std::pow(2.0f, static_cast<float>(props.PhonemeACoarseTuning) / 12.0f);
    const auto pitchB = std::pow(2.0f, static_cast<float>(props.PhonemeBCoarseTuning) / 12.0f);

    auto vowelA = getFiltersByPhoneme(props.PhonemeA, frequency, pitchA);
    auto vowelB = getFiltersByPhoneme(props.PhonemeB, frequency, pitchB);

    const auto wantTransition = props.Transition;
    /* The trigger is one-shot: consume it on the mixer thread so a later
     * unrelated property update cannot restart the cross-fade.
     */
    mutableProps.Transition = false;

    const auto newPair = std::pair{props.PhonemeA, props.PhonemeB};
    /* Number of samples the cross-fade is allowed to take. A zero duration
     * (or a non-finite/negative value clamped by the AL layer) snaps
     * immediately.
     */
    const auto transitionSamples = static_cast<std::size_t>(
        std::max(props.TransitionTime, 0.0f) * frequency);

    /* Snapshot of a vowel's four formants as plain parameters, so a
     * transition's start/target distributions can be re-blended without
     * touching running filter states.
     */
    const auto toParams = [](std::array<FormantFilter,NumFormants> const& filters)
    {
        auto ret = std::array<FormantParams,NumFormants>{};
        for(auto f=0_uz;f<NumFormants;++f)
        {
            ret[f].mF0Norm = filters[f].mF0Norm;
            ret[f].mGain = filters[f].mGain;
        }
        return ret;
    };

    /* Copy the filter coefficients to the input channels. */
    for(auto i=0_uz;i < slot->Wet.Buffer.size();++i)
    {
        auto &chan = mChans[i];
        const auto samePair = (chan.mCurrentPair == newPair);

        if(wantTransition && !samePair && transitionSamples > 0)
        {
            /* Snapshot the distribution that is actually being heard right
             * now as the start point. If another transition is already in
             * progress, capture its current, partially morphed timbre rather
             * than restarting from the original pair, so the re-edit begins
             * from what is currently audible.
             */
            if(chan.mTransition.mRemaining > 0)
            {
                const auto total = static_cast<float>(std::max(chan.mTransition.mDuration,
                    std::size_t{1}));
                const auto w = std::clamp(
                    1.0f - static_cast<float>(chan.mTransition.mRemaining)/total, 0.0f, 1.0f);
                for(auto v : {VowelAIndex, VowelBIndex})
                    for(auto f=0_uz;f<NumFormants;++f)
                    {
                        /* Compute through temporaries so the new start point
                         * is a clean blend of the previous start and target,
                         * not of values already overwritten in this loop.
                         */
                        const auto f0 = al::lerp(chan.mTransition.mStart[v][f].mF0Norm,
                            chan.mTransition.mTarget[v][f].mF0Norm, w);
                        const auto gain = al::lerp(chan.mTransition.mStart[v][f].mGain,
                            chan.mTransition.mTarget[v][f].mGain, w);
                        chan.mTransition.mStart[v][f] = {f0, gain};
                    }
            }
            else
            {
                std::ranges::copy(toParams(chan.mFormants[VowelAIndex]),
                    chan.mTransition.mStart[VowelAIndex].begin());
                std::ranges::copy(toParams(chan.mFormants[VowelBIndex]),
                    chan.mTransition.mStart[VowelBIndex].begin());
            }
            std::ranges::copy(toParams(vowelA),
                chan.mTransition.mTarget[VowelAIndex].begin());
            std::ranges::copy(toParams(vowelB),
                chan.mTransition.mTarget[VowelBIndex].begin());

            chan.mTransition.mRemaining = transitionSamples;
            chan.mTransition.mDuration = transitionSamples;
            /* The running mFormants keep their coefficients and internal
             * states for now; process() morphs them toward mTarget. The LFO
             * modulation rhythm is untouched.
             */
        }
        else
        {
            /* An untargeted update, an unchanged pair, or a zero-duration
             * transition replaces the filter bank directly, matching the
             * standard EFX behavior. Any in-progress morph is cancelled.
             */
            std::ranges::copy(vowelA, chan.mFormants[VowelAIndex].begin());
            std::ranges::copy(vowelB, chan.mFormants[VowelBIndex].begin());
            chan.mTransition.mRemaining = 0;
        }
        chan.mCurrentPair = newPair;
    }

    mOutTarget = target.Main->Buffer;
    target.Main->setAmbiMixParams(slot->Wet, slot->Gain,
        [this](std::size_t const idx, std::uint8_t const outchan, float const outgain)
    {
        mChans[idx].mTargetChannel = outchan;
        mChans[idx].mTargetGain = outgain;
    });
}

void VmorpherState::process(const size_t samplesToDo,
    const std::span<const FloatBufferLine> samplesIn, const std::span<FloatBufferLine> samplesOut)
    noexcept NONBLOCKING
{
    alignas(16) auto blended = std::array<float,MaxUpdateSamples>{};

    /* Following the EFX specification for a conformant implementation which describes
     * the effect as a pair of 4-band formant filters blended together using an LFO.
     */
    for(auto base=0_uz;base < samplesToDo;)
    {
        const auto td = std::min(MaxUpdateSamples, samplesToDo-base);

        /* The LFO is generated first and unconditionally, so an ongoing
         * phoneme-pair transition never disturbs the modulation rhythm.
         */
        mGetSamples(std::span{mLfo}.first(td), mIndex, mStep);
        mIndex += static_cast<unsigned>(mStep * td);
        mIndex &= WaveformFracMask;

        auto chandata = mChans.begin();
        std::ranges::for_each(samplesIn, [&,this](const FloatConstBufferSpan input)
        {
            const auto outidx = chandata->mTargetChannel;
            if(outidx == InvalidChannelIndex)
            {
                ++chandata;
                return;
            }

            auto &chan = *chandata;
            if(chan.mTransition.mRemaining > 0)
            {
                /* Morph position at the center of this block. The countdown
                 * is in sample units and advances by the same number of
                 * samples regardless of how the render is split into blocks,
                 * so chunked (batched) rendering reaches the new pair at the
                 * same audio time as a single large render.
                 */
                const auto total = static_cast<float>(std::max(chan.mTransition.mDuration,
                    std::size_t{1}));
                const auto remainingAfter = chan.mTransition.mRemaining
                    - std::min(chan.mTransition.mRemaining, td);
                const auto doneCenter = static_cast<float>(chan.mTransition.mDuration)
                    - (static_cast<float>(chan.mTransition.mRemaining + remainingAfter)*0.5f);
                const auto w = std::clamp(doneCenter/total, 0.0f, 1.0f);

                /* Interpolate the running filters' coefficients in place.
                 * Their internal states (mS1/mS2) persist, so the resonance
                 * glides rather than resetting, which keeps the morph
                 * click-free.
                 */
                for(auto v : {VowelAIndex, VowelBIndex})
                    for(auto f=0_uz;f<NumFormants;++f)
                    {
                        const auto &sp = chan.mTransition.mStart[v][f];
                        const auto &tp = chan.mTransition.mTarget[v][f];
                        chan.mFormants[v][f].setCoefficients(
                            al::lerp(sp.mF0Norm, tp.mF0Norm, w),
                            al::lerp(sp.mGain, tp.mGain, w));
                    }

                chan.mTransition.mRemaining = remainingAfter;
                if(remainingAfter == 0)
                {
                    /* Snap exactly onto the target coefficients to avoid any
                     * accumulated rounding drift once the morph completes.
                     */
                    for(auto v : {VowelAIndex, VowelBIndex})
                        for(auto f=0_uz;f<NumFormants;++f)
                            chan.mFormants[v][f].setCoefficients(
                                chan.mTransition.mTarget[v][f].mF0Norm,
                                chan.mTransition.mTarget[v][f].mGain);
                }
            }

            const auto vowelA = std::span{chan.mFormants[VowelAIndex]};
            const auto vowelB = std::span{chan.mFormants[VowelBIndex]};

            /* Process first vowel. */
            std::ranges::fill(mSampleBufferA | std::views::take(td), 0.0f);
            vowelA[0].process(&input[base], mSampleBufferA.data(), td);
            vowelA[1].process(&input[base], mSampleBufferA.data(), td);
            vowelA[2].process(&input[base], mSampleBufferA.data(), td);
            vowelA[3].process(&input[base], mSampleBufferA.data(), td);

            /* Process second vowel. */
            std::ranges::fill(mSampleBufferB | std::views::take(td), 0.0f);
            vowelB[0].process(&input[base], mSampleBufferB.data(), td);
            vowelB[1].process(&input[base], mSampleBufferB.data(), td);
            vowelB[2].process(&input[base], mSampleBufferB.data(), td);
            vowelB[3].process(&input[base], mSampleBufferB.data(), td);

            for(auto i=0_uz;i < td;++i)
                blended[i] = al::lerp(mSampleBufferA[i], mSampleBufferB[i], mLfo[i]);

            /* Now, mix the processed sound data to the output. */
            MixSamples(std::span{blended}.first(td), std::span{samplesOut[outidx]}.subspan(base),
                chan.mCurrentGain, chan.mTargetGain, samplesToDo-base);
            ++chandata;
        });

        base += td;
    }
}


struct VmorpherStateFactory final : public EffectStateFactory {
    al::intrusive_ptr<EffectState> create() override
    { return al::intrusive_ptr<EffectState>{new VmorpherState{}}; }
};

} // namespace

auto VmorpherStateFactory_getFactory() -> EffectStateFactory&
{
    static auto VmorpherFactory = VmorpherStateFactory{};
    return VmorpherFactory;
}
