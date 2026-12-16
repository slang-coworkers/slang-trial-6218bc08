//TEST:SIMPLE(filecheck=CHECK_ARCH): -target ptx -entry computeMain -capability cuda_sm_8_0 -Xnvrtc --gpu-architecture=compute_86
//TEST:SIMPLE(filecheck=CHECK_FMAD): -target ptx -entry computeMain -capability cuda_sm_8_0 -Xnvrtc --gpu-architecture=compute_86 -Xnvrtc --fmad=false

// Session-level downstream arguments for one tool must reach the tool together: an
// explicit NVRTC architecture suppresses the capability-derived one (here `cuda_sm_8_0`
// would derive sm_80), and an unrelated second argument for the same tool applies without
// disturbing the first. The first case keeps NVRTC's default multiply-add contraction,
// the second disables it with `--fmad=false`.
//
// The command line cannot express the cross-level variant of this contract, where
// `linkWithOptions` adds downstream arguments on top of the session's; its regression
// test is tools/slang-unit-test/unit-test-nvrtc-link-options.cpp, which exercises the
// same merge through the compilation API.
//
// Use established architectures so this test does not need the latest CUDA toolkit.

RWStructuredBuffer<float> outputBuffer;

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain()
{
    // Operands come from the buffer so the multiply-add cannot be constant-folded.
    float a = outputBuffer[0], b = outputBuffer[1], c = outputBuffer[2];
    outputBuffer[3] = a * b + c;
}

//CHECK_ARCH: result code = 0
//CHECK_ARCH-NEXT: standard error = {
//CHECK_ARCH-NEXT: }
//CHECK_ARCH: .target sm_86
//CHECK_ARCH: fma.rn

//CHECK_FMAD: result code = 0
//CHECK_FMAD-NEXT: standard error = {
//CHECK_FMAD-NEXT: }
//CHECK_FMAD: .target sm_86
//CHECK_FMAD-NOT: fma.rn
//CHECK_FMAD: mul.rn.f32
//CHECK_FMAD-NOT: fma.rn
//CHECK_FMAD: add.rn.f32
//CHECK_FMAD-NOT: fma.rn
