// unit-test-nvrtc-link-options.cpp
//
// Regression test for #13436: adding a downstream option through
// IComponentType::linkWithOptions must not drop the session's arguments for the same
// downstream tool. Downstream argument entries for one tool compose across the
// session/target and component option-set levels; only an exactly equal entry is a
// duplicate.
//
// The scenario mirrors the issue's reproduction: a session selects
// `--gpu-architecture=compute_86` for NVRTC, the target's capability is `_cuda_sm_8_0`,
// and linkWithOptions adds an unrelated NVRTC option (`--fmad=false`). Before the fix
// the session's architecture was dropped and the capability-derived `sm_80` was emitted.
//
// NVRTC compiles to PTX without a GPU, so the test only needs a loadable NVRTC;
// otherwise it reports Ignored.

#include "slang-com-ptr.h"
#include "slang.h"
#include "unit-test/slang-unit-test.h"

#include <string.h>

using namespace Slang;

namespace
{

// Link the module and entry point, adding `linkOptionCount` entries through
// linkWithOptions like an API client that passes per-link options, then return the PTX
// for the entry point.
SlangResult compileToPTX(
    slang::ISession* session,
    slang::IModule* module,
    slang::IEntryPoint* entryPoint,
    uint32_t linkOptionCount,
    slang::CompilerOptionEntry const* linkOptions,
    ComPtr<slang::IBlob>& outCode)
{
    ComPtr<slang::IBlob> diagnostics;

    slang::IComponentType* components[] = {module, entryPoint};
    ComPtr<slang::IComponentType> compositeProgram;
    SLANG_RETURN_ON_FAIL(session->createCompositeComponentType(
        components,
        2,
        compositeProgram.writeRef(),
        diagnostics.writeRef()));

    ComPtr<slang::IComponentType> linkedProgram;
    SLANG_RETURN_ON_FAIL(compositeProgram->linkWithOptions(
        linkedProgram.writeRef(),
        linkOptionCount,
        linkOptions,
        diagnostics.writeRef()));

    return linkedProgram->getEntryPointCode(0, 0, outCode.writeRef(), diagnostics.writeRef());
}

// The `.target` directive names the architecture NVRTC generated the PTX for.
bool ptxTargetIs(const ComPtr<slang::IBlob>& code, const char* expected)
{
    std::string ptx(static_cast<const char*>(code->getBufferPointer()), code->getBufferSize());
    auto pos = ptx.find(".target ");
    if (pos == std::string::npos)
        return false;
    auto line = ptx.substr(pos, ptx.find('\n', pos) - pos);
    return line == expected;
}

bool ptxContains(const ComPtr<slang::IBlob>& code, const char* text)
{
    std::string ptx(static_cast<const char*>(code->getBufferPointer()), code->getBufferSize());
    return ptx.find(text) != std::string::npos;
}

} // namespace

SLANG_UNIT_TEST(nvrtcLinkOptionsPreserveSessionDownstreamArgs)
{
    slang::IGlobalSession* globalSession = unitTestContext->slangGlobalSession;

    if (SLANG_FAILED(globalSession->checkPassThroughSupport(SLANG_PASS_THROUGH_NVRTC)))
    {
        SLANG_IGNORE_TEST;
    }

    // The session selects compute_86 for NVRTC; the target's capability would derive
    // compute_80. An explicit downstream architecture suppresses the derived one, so the
    // emitted `.target` line shows which argument survived the option-set merge.
    slang::CompilerOptionEntry capability = {};
    capability.name = slang::CompilerOptionName::Capability;
    capability.value.kind = slang::CompilerOptionValueKind::Int;
    capability.value.intValue0 = globalSession->findCapability("_cuda_sm_8_0");

    slang::TargetDesc targetDesc = {};
    targetDesc.format = SLANG_PTX;
    targetDesc.compilerOptionEntries = &capability;
    targetDesc.compilerOptionEntryCount = 1;

    slang::CompilerOptionEntry architecture = {};
    architecture.name = slang::CompilerOptionName::DownstreamArgs;
    architecture.value.kind = slang::CompilerOptionValueKind::String;
    architecture.value.stringValue0 = "nvrtc";
    architecture.value.stringValue1 = "--gpu-architecture=compute_86";

    slang::SessionDesc sessionDesc = {};
    sessionDesc.targetCount = 1;
    sessionDesc.targets = &targetDesc;
    sessionDesc.compilerOptionEntries = &architecture;
    sessionDesc.compilerOptionEntryCount = 1;

    ComPtr<slang::ISession> session;
    SLANG_CHECK_ABORT(
        SLANG_SUCCEEDED(globalSession->createSession(sessionDesc, session.writeRef())));

    // Operands come from the buffer so the multiply-add cannot be constant-folded, and
    // `fma.rn` in the output shows whether `--fmad=false` took effect.
    auto module = session->loadModuleFromSourceString(
        "m",
        "m.slang",
        "RWStructuredBuffer<float> outputBuffer;\n"
        "[shader(\"compute\")]\n"
        "[numthreads(1, 1, 1)]\n"
        "void computeMain(uint3 tid : SV_DispatchThreadID)\n"
        "{\n"
        "    float a = outputBuffer[0], b = outputBuffer[1], c = outputBuffer[2];\n"
        "    outputBuffer[3] = a * b + c;\n"
        "}\n",
        nullptr);
    SLANG_CHECK_ABORT(module != nullptr);

    ComPtr<slang::IEntryPoint> entryPoint;
    module->findAndCheckEntryPoint(
        "computeMain",
        SLANG_STAGE_COMPUTE,
        entryPoint.writeRef(),
        nullptr);
    SLANG_CHECK_ABORT(entryPoint != nullptr);

    // No link options: the session's architecture applies, and NVRTC contracts the
    // multiply-add by default.
    {
        ComPtr<slang::IBlob> code;
        SLANG_CHECK_ABORT(
            SLANG_SUCCEEDED(compileToPTX(session, module, entryPoint, 0, nullptr, code)));
        SLANG_CHECK_ABORT(code != nullptr && code->getBufferSize() != 0);
        SLANG_CHECK(ptxTargetIs(code, ".target sm_86"));
        SLANG_CHECK(ptxContains(code, "fma.rn"));
    }

    // An unrelated NVRTC option at link time must compose with, not replace, the
    // session's NVRTC arguments: the target stays sm_86 and `--fmad=false` takes effect.
    {
        slang::CompilerOptionEntry fmad = {};
        fmad.name = slang::CompilerOptionName::DownstreamArgs;
        fmad.value.kind = slang::CompilerOptionValueKind::String;
        fmad.value.stringValue0 = "nvrtc";
        fmad.value.stringValue1 = "--fmad=false";
        ComPtr<slang::IBlob> code;
        SLANG_CHECK_ABORT(
            SLANG_SUCCEEDED(compileToPTX(session, module, entryPoint, 1, &fmad, code)));
        SLANG_CHECK(ptxTargetIs(code, ".target sm_86"));
        SLANG_CHECK(!ptxContains(code, "fma.rn"));
        SLANG_CHECK(ptxContains(code, "mul.rn.f32"));
        SLANG_CHECK(ptxContains(code, "add.rn.f32"));
    }

    // A link option that is not a downstream argument must not disturb the session's
    // arguments either.
    {
        slang::CompilerOptionEntry optimization = {};
        optimization.name = slang::CompilerOptionName::Optimization;
        optimization.value.kind = slang::CompilerOptionValueKind::Int;
        optimization.value.intValue0 = 1;
        ComPtr<slang::IBlob> code;
        SLANG_CHECK_ABORT(
            SLANG_SUCCEEDED(compileToPTX(session, module, entryPoint, 1, &optimization, code)));
        SLANG_CHECK(ptxTargetIs(code, ".target sm_86"));
    }
}
