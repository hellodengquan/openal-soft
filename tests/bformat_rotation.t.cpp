/*
 * Head-tracking playback of a first-order B-format soundfield.
 *
 * These tests exercise the first-order ambisonic renderer through an
 * ACN/N3D order-1 B-format loopback device.  A world-fixed soundfield is
 * encoded into a B-format buffer, and the listener is then turned (yaw) or
 * tilted (pitch).  Rendering reads the resulting B-format mix back through
 * the loopback extension, so the assertions describe the soundfield channel
 * conventions directly:
 *
 *  - ACN channel order for order 1 is W, Y, Z, X.
 *  - FuMa channel order for order 1 is W, X, Y, Z.
 *  - N3D directional channels are sqrt(3) times the unit direction;
 *    SN3D and FuMa directional channels are the unit direction.
 *  - N3D W is the unit omni level; FuMa W is 1/sqrt(2) of that (the classic
 *    -3dB "maxN" W convention), and the renderer compensates for it.
 *
 * Ambisonic coordinates relate to OpenAL coordinates as
 *     ambi Y = -OpenAL X,  ambi Z = OpenAL Y,  ambi X = -OpenAL Z,
 * i.e. a plane wave arriving from OpenAL direction d encodes the
 * directional channels as (Y, Z, X) = (-d.x, d.y, -d.z).
 *
 * The expected results below come from encoding the same physical direction
 * directly in the listener's own frame: turning the head must be equivalent
 * to re-encoding a world-fixed direction in the rotated head frame.
 */

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include "AL/al.h"
#include "AL/alc.h"
#include "AL/alext.h"


namespace {

constexpr auto SampleRate = 48000u;
constexpr auto BlockSamples = 256u;
/* Render several blocks so the voice parameters (which are applied by the
 * mixer thread) are fully settled before the frame is read.
 */
constexpr auto RenderBlocks = 3u;
constexpr auto Tolerance = 1e-4f;

constexpr auto Sqrt3 = 1.7320508075688772f;
constexpr auto InvSqrt2 = 0.70710678118654752f;
constexpr auto HalfPi = 1.5707963267948966f;


struct Pose {
    std::array<float, 3> At; /* Forward (OpenAL -Z by default). */
    std::array<float, 3> Up;
};

[[nodiscard]] auto ToOrientation(Pose const &pose) noexcept -> std::array<float, 6>
{ return {pose.At[0], pose.At[1], pose.At[2], pose.Up[0], pose.Up[1], pose.Up[2]}; }


/* The three first-order B-format representations used by the API:
 * channel ordering (ACN vs. FuMa) and normalization (N3D, SN3D, FuMa).
 */
enum class Repr { AcnN3D, AcnSN3D, FuMa };

struct ReprInfo {
    ALenum Layout;
    ALenum Scaling;
};

[[nodiscard]] constexpr auto GetReprInfo(Repr const repr) noexcept -> ReprInfo
{
    switch(repr)
    {
    case Repr::AcnN3D: return {AL_ACN_SOFT, AL_N3D_SOFT};
    case Repr::AcnSN3D: return {AL_ACN_SOFT, AL_SN3D_SOFT};
    case Repr::FuMa: return {AL_FUMA_SOFT, AL_FUMA_SOFT};
    }
    return {AL_ACN_SOFT, AL_N3D_SOFT};
}


/* Equivalent of the listener's local frame, expressed in the normal OpenAL
 * convention: X points right, Y up, Z backwards.
 */
struct Frame {
    std::array<float, 3> Right;
    std::array<float, 3> Up;
    std::array<float, 3> At;
};

[[nodiscard]] auto Normalize(std::array<float, 3> v) noexcept -> std::array<float, 3>
{
    auto const len = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    if(len > 0.0f)
        return {v[0]/len, v[1]/len, v[2]/len};
    return {0.0f, 0.0f, 0.0f};
}

[[nodiscard]] auto Cross(std::array<float, 3> const &a, std::array<float, 3> const &b) noexcept
    -> std::array<float, 3>
{
    return {a[1]*b[2] - a[2]*b[1],
            a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0]};
}

[[nodiscard]] auto Dot(std::array<float, 3> const &a, std::array<float, 3> const &b) noexcept
    -> float
{ return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }

[[nodiscard]] auto MakeFrame(Pose const &pose) noexcept -> Frame
{
    auto const at = Normalize(pose.At);
    auto const up = Normalize(pose.Up);
    /* Right = At x Up, which gives +X for the default (front, up) pose. */
    return Frame{Normalize(Cross(at, up)), up, at};
}


/* The first-order N3D/ACN channels the renderer must produce for a world-fixed
 * plane wave arriving from `Dir` (OpenAL coordinates), when the listener is
 * in the given pose.  This is a direct re-encode of the direction in the
 * listener frame, independent of the renderer's rotation-matrix code.
 */
[[nodiscard]] auto ExpectedN3D(std::array<float, 3> const &dir, Pose const &pose) noexcept
    -> std::array<float, 4>
{
    auto const frame = MakeFrame(pose);
    auto const d = Normalize(dir);

    /* OpenAL-space components in the listener frame. */
    auto const xLocal = Dot(d, frame.Right);
    auto const yLocal = Dot(d, frame.Up);
    auto const zLocal = -Dot(d, frame.At);

    /* ACN order 1 is W, Y, Z, X with ambi Y=-X, ambi Z=Y, ambi X=-Z. */
    return {1.0f,
            Sqrt3 * -xLocal, /* ACN 1 (Y) */
            Sqrt3 *  yLocal, /* ACN 2 (Z) */
            Sqrt3 * -zLocal}; /* ACN 3 (X) */
}


/* Encodes a world-fixed plane wave into a first-order B-format frame using
 * the requested channel ordering and normalization.
 */
[[nodiscard]] auto MakeFrameSamples(Repr const repr, std::array<float, 3> const &dir)
    -> std::array<float, 4>
{
    auto const d = Normalize(dir);

    /* Ambisonic directional components of a plane wave from OpenAL dir. */
    auto const ambiY = -d[0];
    auto const ambiZ =  d[1];
    auto const ambiX = -d[2];

    switch(repr)
    {
    case Repr::AcnN3D:
        /* ACN order is W, Y, Z, X; N3D scales the directional channels by
         * sqrt(3).
         */
        return {1.0f, Sqrt3*ambiY, Sqrt3*ambiZ, Sqrt3*ambiX};
    case Repr::AcnSN3D:
        /* ACN order is W, Y, Z, X; SN3D keeps the directional channels at
         * unit scale.
         */
        return {1.0f, ambiY, ambiZ, ambiX};
    case Repr::FuMa:
        /* FuMa order is W, X, Y, Z; W carries the classic -3dB factor and the
         * directional channels are unit scale (same as SN3D).
         */
        return {InvSqrt2, ambiX, ambiY, ambiZ};
    }
    return {1.0f, 0.0f, 0.0f, 0.0f};
}


/* RAII wrapper around an ACN/N3D order-1 B-format loopback device. */
class BFormatLoopback {
    ALCdevice *mDevice{};
    ALCcontext *mContext{};

public:
    BFormatLoopback()
    {
        auto const open = reinterpret_cast<LPALCLOOPBACKOPENDEVICESOFT>(
            alGetProcAddress("alcLoopbackOpenDeviceSOFT"));
        if(!open) return;

        mDevice = open(nullptr);
        if(!mDevice) return;

        auto const attribs = std::array<ALCint, 13>{
            ALC_FREQUENCY, static_cast<ALCint>(SampleRate),
            ALC_FORMAT_CHANNELS_SOFT, ALC_BFORMAT3D_SOFT,
            ALC_FORMAT_TYPE_SOFT, ALC_FLOAT_SOFT,
            ALC_AMBISONIC_LAYOUT_SOFT, ALC_ACN_SOFT,
            ALC_AMBISONIC_SCALING_SOFT, ALC_N3D_SOFT,
            ALC_AMBISONIC_ORDER_SOFT, 1,
            0};
        mContext = alcCreateContext(mDevice, attribs.data());
        if(!mContext)
        {
            alcCloseDevice(mDevice);
            mDevice = nullptr;
            return;
        }
        alcMakeContextCurrent(mContext);
    }

    ~BFormatLoopback()
    {
        if(mContext)
        {
            alcMakeContextCurrent(nullptr);
            alcDestroyContext(mContext);
        }
        if(mDevice)
            alcCloseDevice(mDevice);
    }

    BFormatLoopback(const BFormatLoopback&) = delete;
    BFormatLoopback& operator=(const BFormatLoopback&) = delete;

    [[nodiscard]] auto Good() const noexcept -> bool
    { return mDevice && mContext; }

    [[nodiscard]] auto Device() const noexcept -> ALCdevice* { return mDevice; }
};


[[nodiscard]] auto LoopbackBFormatSupported() -> bool
{
    return alcIsExtensionPresent(nullptr, "ALC_SOFT_loopback") != ALC_FALSE
        && alcIsExtensionPresent(nullptr, "ALC_SOFT_loopback_bformat") != ALC_FALSE
        && alGetProcAddress("alcLoopbackOpenDeviceSOFT") != nullptr
        && alGetProcAddress("alcRenderSamplesSOFT") != nullptr;
}


/* Plays a constant first-order B-format frame (in the given representation)
 * with a world-relative source in the source's local frame (identity
 * orientation, so the buffer's front is the source's front), rotates the
 * listener, renders a few blocks, and returns the last rendered ACN/N3D
 * frame.  A fresh device per call keeps each measurement isolated.
 */
[[nodiscard]] auto RenderField(Repr const repr, std::array<float, 3> const &dir,
    Pose const &listener) -> std::array<float, 4>
{
    auto const info = GetReprInfo(repr);
    auto const frame = MakeFrameSamples(repr, dir);

    BFormatLoopback loopback;
    if(!loopback.Good())
        return {};

    auto render = reinterpret_cast<LPALCRENDERSAMPLESSOFT>(
        alGetProcAddress("alcRenderSamplesSOFT"));
    if(!render)
        return {};

    std::vector<float> data;
    data.reserve(frame.size()*BlockSamples);
    for(auto i = 0u;i < BlockSamples;++i)
        data.insert(data.end(), frame.begin(), frame.end());

    auto buffer = ALuint{};
    auto source = ALuint{};
    alGenBuffers(1, &buffer);
    alGenSources(1, &source);

    /* Set the buffer's ambisonic conventions before uploading the samples. */
    alBufferi(buffer, AL_UNPACK_AMBISONIC_ORDER_SOFT, 1);
    alBufferi(buffer, AL_AMBISONIC_LAYOUT_SOFT, info.Layout);
    alBufferi(buffer, AL_AMBISONIC_SCALING_SOFT, info.Scaling);
    alBufferData(buffer, AL_FORMAT_BFORMAT3D_FLOAT32, data.data(),
        static_cast<ALsizei>(data.size()*sizeof(float)), static_cast<ALsizei>(SampleRate));

    /* World-relative source at the origin with identity orientation: the
     * buffer's B-format field is then the source-local world field.
     */
    alSourcei(source, AL_BUFFER, static_cast<ALint>(buffer));
    alSourcei(source, AL_LOOPING, AL_TRUE);
    alSourcei(source, AL_SOURCE_RELATIVE, AL_FALSE);
    alSource3f(source, AL_POSITION, 0.0f, 0.0f, 0.0f);
    auto const srcOrient = std::array<ALfloat, 6>{0.0f, 0.0f, -1.0f, 0.0f, 1.0f, 0.0f};
    alSourcefv(source, AL_ORIENTATION, srcOrient.data());

    auto const listenerOrient = ToOrientation(listener);
    alListenerfv(AL_ORIENTATION, listenerOrient.data());

    alSourcePlay(source);

    std::vector<float> out(4*BlockSamples, 0.0f);
    for(auto i = 0u;i < RenderBlocks;++i)
        render(loopback.Device(), out.data(), static_cast<ALCsizei>(BlockSamples));

    auto result = std::array<float, 4>{};
    auto const last = out.size() - 4;
    for(auto i = 0u;i < 4;++i)
        result[i] = out[last+i];

    alSourceStop(source);
    alDeleteSources(1, &source);
    alDeleteBuffers(1, &buffer);

    return result;
}


void ExpectNear(std::array<float, 4> const &actual, std::array<float, 4> const &expected,
    float tolerance = Tolerance)
{
    for(auto i = 0u;i < 4;++i)
        EXPECT_NEAR(actual[i], expected[i], tolerance) << "channel " << i;
}

} // namespace


class BFormatRotationTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        if(!LoopbackBFormatSupported())
            GTEST_SKIP() << "Loopback B-format rendering is not available";
    }
};


/* A given world direction must decode to the same panning and relative levels
 * no matter which channel ordering (ACN/FuMa) or normalization (N3D/SN3D/
 * FuMa) was used to encode it.  The comparison is made both between the
 * representations and against a direct encode in listener coordinates.
 */
TEST_F(BFormatRotationTest, RepresentationsAgree)
{
    auto const dirs = std::array{
        std::array{ 0.0f,  0.0f, -1.0f}, /* front */
        std::array{ 1.0f,  0.0f,  0.0f}, /* right */
        std::array{-1.0f,  0.0f,  0.0f}, /* left */
        std::array{ 0.0f,  1.0f,  0.0f}, /* up */
        std::array{ 0.0f, -1.0f,  0.0f}, /* down */
        std::array{ 1.0f,  1.0f, -1.0f}, /* front-right-up, mixed ordering */
    };
    auto const reps = std::array{Repr::AcnN3D, Repr::AcnSN3D, Repr::FuMa};
    auto const identity = Pose{{0.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 0.0f}};

    for(auto const &dir : dirs)
    {
        auto const expected = ExpectedN3D(dir, identity);

        for(auto const repr : reps)
        {
            auto const actual = RenderField(repr, dir, identity);
            ExpectNear(actual, expected);
        }
    }
}


/* The same equivalence must survive a turned listener: rotating the head is
 * exactly re-encoding the world direction in the rotated frame.
 */
TEST_F(BFormatRotationTest, RepresentationsAgreeWhileTurning)
{
    auto const dirs = std::array{
        std::array{ 0.0f,  0.0f, -1.0f},
        std::array{ 1.0f,  1.0f, -1.0f},
        std::array{-1.0f,  1.0f,  1.0f},
    };
    auto const poses = std::array{
        Pose{{ 1.0f, 0.0f,  0.0f}, {0.0f, 1.0f,  0.0f}}, /* yaw right */
        Pose{{-1.0f, 0.0f,  0.0f}, {0.0f, 1.0f,  0.0f}}, /* yaw left */
        Pose{{ 0.0f, 0.6f, -0.8f}, {0.0f, 0.8f,  0.6f}}, /* pitched up */
    };
    auto const reps = std::array{Repr::AcnN3D, Repr::AcnSN3D, Repr::FuMa};

    for(auto const &dir : dirs)
    {
        for(auto const &pose : poses)
        {
            auto const expected = ExpectedN3D(dir, pose);
            for(auto const repr : reps)
                ExpectNear(RenderField(repr, dir, pose), expected);
        }
    }
}


/* Yawing the listener toward +X must place a world-front direction on the
 * listener's left, and toward -X on the right.  A world-right direction swings
 * forward when facing +X and behind when facing -X, while an overhead
 * direction stays overhead (yaw keeps the vertical axis fixed).  Turning
 * around must not alter the level of the omni component.
 */
TEST_F(BFormatRotationTest, ListenerYawMapsToSides)
{
    auto const front = std::array{0.0f, 0.0f, -1.0f};
    auto const right = std::array{1.0f, 0.0f, 0.0f};
    auto const up = std::array{0.0f, 1.0f, 0.0f};
    auto const ahead = Pose{{0.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 0.0f}};
    auto const yawRight = Pose{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
    auto const yawLeft = Pose{{-1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};

    /* Front field.  Identity: still straight ahead, ambi X = +sqrt(3). */
    auto const frontAhead = RenderField(Repr::AcnN3D, front, ahead);
    ExpectNear(frontAhead, {1.0f, 0.0f, 0.0f, Sqrt3});

    /* Facing +X (turn right): the world-front sound is now hard left, i.e.
     * ambi Y = +sqrt(3), no front/back component.
     */
    auto const frontTurnedRight = RenderField(Repr::AcnN3D, front, yawRight);
    ExpectNear(frontTurnedRight, {1.0f, Sqrt3, 0.0f, 0.0f});

    /* Facing -X (turn left): mirrored to the right, ambi Y = -sqrt(3). */
    auto const frontTurnedLeft = RenderField(Repr::AcnN3D, front, yawLeft);
    ExpectNear(frontTurnedLeft, {1.0f, -Sqrt3, 0.0f, 0.0f});

    /* Right field.  Identity: hard right, ambi Y = -sqrt(3). */
    auto const rightAhead = RenderField(Repr::AcnN3D, right, ahead);
    ExpectNear(rightAhead, {1.0f, -Sqrt3, 0.0f, 0.0f});

    /* Facing +X: the world-right sound is now straight ahead, ambi X =
     * +sqrt(3). */
    auto const rightTurnedRight = RenderField(Repr::AcnN3D, right, yawRight);
    ExpectNear(rightTurnedRight, {1.0f, 0.0f, 0.0f, Sqrt3});

    /* Facing -X: the world-right sound is now behind, ambi X = -sqrt(3). */
    auto const rightTurnedLeft = RenderField(Repr::AcnN3D, right, yawLeft);
    ExpectNear(rightTurnedLeft, {1.0f, 0.0f, 0.0f, -Sqrt3});

    /* Overhead field stays overhead regardless of yaw, ambi Z = +sqrt(3). */
    auto const upAhead = RenderField(Repr::AcnN3D, up, ahead);
    auto const upTurnedRight = RenderField(Repr::AcnN3D, up, yawRight);
    auto const upTurnedLeft = RenderField(Repr::AcnN3D, up, yawLeft);
    ExpectNear(upAhead, {1.0f, 0.0f, Sqrt3, 0.0f});
    ExpectNear(upTurnedRight, {1.0f, 0.0f, Sqrt3, 0.0f});
    ExpectNear(upTurnedLeft, {1.0f, 0.0f, Sqrt3, 0.0f});

    /* The omni (W) level is identical before and after turning. */
    EXPECT_FLOAT_EQ(frontAhead[0], frontTurnedRight[0]);
    EXPECT_FLOAT_EQ(frontAhead[0], frontTurnedLeft[0]);
    EXPECT_FLOAT_EQ(rightAhead[0], rightTurnedRight[0]);
    EXPECT_FLOAT_EQ(rightAhead[0], rightTurnedLeft[0]);
    EXPECT_FLOAT_EQ(upAhead[0], upTurnedRight[0]);
    EXPECT_FLOAT_EQ(upAhead[0], upTurnedLeft[0]);
}


/* Pitching the head up must move a world-front direction below the listener
 * (negative ambi Z for first order here), with the matching azimuth
 * component; pitching down mirrors it.  An overhead field swings in front of
 * the listener when looking up, and behind when looking down.  The omni level
 * is unchanged.
 */
TEST_F(BFormatRotationTest, ListenerPitchMapsToVertical)
{
    auto const front = std::array{0.0f, 0.0f, -1.0f};
    auto const up = std::array{0.0f, 1.0f, 0.0f};
    auto const s = std::sin(HalfPi/1.5f); /* sin(60 deg) */
    auto const c = std::cos(HalfPi/1.5f); /* cos(60 deg) */
    auto const pitchUp = Pose{{0.0f, s, -c}, {0.0f, c, s}};
    auto const pitchDown = Pose{{0.0f, -s, -c}, {0.0f, c, -s}};

    /* Front field: drops below (negative ambi Z) while keeping a frontal
     * component. */
    auto const frontUp = RenderField(Repr::AcnN3D, front, pitchUp);
    ExpectNear(frontUp, {1.0f, 0.0f, -Sqrt3*s, Sqrt3*c});

    auto const frontDown = RenderField(Repr::AcnN3D, front, pitchDown);
    ExpectNear(frontDown, {1.0f, 0.0f, Sqrt3*s, Sqrt3*c});

    /* Overhead field: looking up puts it in front (ambi X = +sqrt(3)*sin),
     * looking down puts it behind, in both cases with the reduced up
     * component.
     */
    auto const upUp = RenderField(Repr::AcnN3D, up, pitchUp);
    ExpectNear(upUp, {1.0f, 0.0f, Sqrt3*c, Sqrt3*s});

    auto const upDown = RenderField(Repr::AcnN3D, up, pitchDown);
    ExpectNear(upDown, {1.0f, 0.0f, Sqrt3*c, -Sqrt3*s});

    EXPECT_FLOAT_EQ(frontUp[0], frontDown[0]);
    EXPECT_FLOAT_EQ(upUp[0], upDown[0]);
}


/* A field with only the omni component has the same response for every
 * listener orientation: W unchanged, directional channels silent.
 */
TEST_F(BFormatRotationTest, OmniComponentInvariant)
{
    auto const omniDir = std::array{0.0f, 0.0f, 0.0f};
    auto const identity = std::array<float, 4>{1.0f, 0.0f, 0.0f, 0.0f};

    auto const poses = std::array{
        Pose{{ 0.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 0.0f}}, /* ahead */
        Pose{{ 1.0f, 0.0f,  0.0f}, {0.0f, 1.0f, 0.0f}}, /* yaw right */
        Pose{{-1.0f, 0.0f,  0.0f}, {0.0f, 1.0f, 0.0f}}, /* yaw left */
        Pose{{ 0.0f, 0.6f, -0.8f}, {0.0f, 0.8f, 0.6f}}, /* pitched up */
        Pose{{ 0.0f,-0.6f, -0.8f}, {0.0f, 0.8f,-0.6f}}, /* pitched down */
    };

    for(auto const &pose : poses)
        ExpectNear(RenderField(Repr::AcnN3D, omniDir, pose), identity);

    /* FuMa's -3dB W convention must be compensated to the same absolute
     * omni level.
     */
    for(auto const &pose : poses)
        ExpectNear(RenderField(Repr::FuMa, omniDir, pose), identity);
}
