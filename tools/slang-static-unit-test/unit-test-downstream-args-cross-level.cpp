// unit-test-downstream-args-cross-level.cpp
//
// Tests for how `DownstreamArgs` entries merge across option-set levels
// (`CompilerOptionSet::inheritFrom` / `overrideWith`), the mechanism behind
// TargetProgram's merge of component (link-time) options over target/session options
// (#13436). Same-tool entries compose; only an exactly equal entry is a duplicate.

#include "slang/slang-compiler-options.h"
#include "unit-test/slang-unit-test.h"

using namespace Slang;

namespace
{

CompilerOptionValue downstreamArgsValue(const char* tool, const char* args)
{
    CompilerOptionValue value;
    value.kind = CompilerOptionValueKind::String;
    value.stringValue = tool;
    value.stringValue2 = args;
    return value;
}

} // namespace

// TargetProgram merges the component's own options (more specific, e.g. the link-time
// arguments that linkWithOptions records) over the target's options (which hold the
// session's defaults): inherit first, then override. Same-tool downstream arguments from
// both levels must survive, with the more specific level last, so a repeated flag
// resolves the way downstream tools resolve it: last wins.
SLANG_UNIT_TEST(downstreamArgsComposeAcrossOptionSetLevels)
{
    CompilerOptionSet targetOptions;
    targetOptions.add(
        CompilerOptionName::DownstreamArgs,
        downstreamArgsValue("nvrtc", "--gpu-architecture=compute_86"));

    CompilerOptionSet componentOptions;
    componentOptions.add(
        CompilerOptionName::DownstreamArgs,
        downstreamArgsValue("nvrtc", "--fmad=false"));

    CompilerOptionSet merged;
    merged.inheritFrom(targetOptions);
    merged.overrideWith(componentOptions);

    List<String> args = merged.getDownstreamArgs(String("nvrtc"));
    SLANG_CHECK_ABORT(args.getCount() == 2);
    SLANG_CHECK(args[0] == "--gpu-architecture=compute_86");
    SLANG_CHECK(args[1] == "--fmad=false");
}

// Re-merging the same lower-level options (the request and target layers each inherit the
// session's options) stays idempotent: an exactly equal entry is a duplicate and is not
// added again, so no argument is passed twice.
SLANG_UNIT_TEST(downstreamArgsMergeIsIdempotentForEqualEntries)
{
    CompilerOptionSet sessionOptions;
    sessionOptions.add(
        CompilerOptionName::DownstreamArgs,
        downstreamArgsValue("nvrtc", "--gpu-architecture=compute_86"));

    CompilerOptionSet merged;
    merged.inheritFrom(sessionOptions);
    merged.inheritFrom(sessionOptions);

    List<String> args = merged.getDownstreamArgs(String("nvrtc"));
    SLANG_CHECK_ABORT(args.getCount() == 1);
    SLANG_CHECK(args[0] == "--gpu-architecture=compute_86");
}

// A more specific level that repeats a lower level's argument exactly still merges to a
// single entry.
SLANG_UNIT_TEST(downstreamArgsEqualEntriesAcrossLevelsCollapse)
{
    CompilerOptionSet targetOptions;
    targetOptions.add(
        CompilerOptionName::DownstreamArgs,
        downstreamArgsValue("nvrtc", "--fmad=false"));

    CompilerOptionSet componentOptions;
    componentOptions.add(
        CompilerOptionName::DownstreamArgs,
        downstreamArgsValue("nvrtc", "--fmad=false"));

    CompilerOptionSet merged;
    merged.inheritFrom(targetOptions);
    merged.overrideWith(componentOptions);

    List<String> args = merged.getDownstreamArgs(String("nvrtc"));
    SLANG_CHECK_ABORT(args.getCount() == 1);
}

// Entries for other tools are unaffected by same-tool composition.
SLANG_UNIT_TEST(downstreamArgsForOtherToolsComposeIndependently)
{
    CompilerOptionSet targetOptions;
    targetOptions.add(
        CompilerOptionName::DownstreamArgs,
        downstreamArgsValue("nvrtc", "--gpu-architecture=compute_86"));

    CompilerOptionSet componentOptions;
    componentOptions.add(
        CompilerOptionName::DownstreamArgs,
        downstreamArgsValue("llvm", "--ignore-x-err"));
    componentOptions.add(
        CompilerOptionName::DownstreamArgs,
        downstreamArgsValue("nvrtc", "--fmad=false"));

    CompilerOptionSet merged;
    merged.inheritFrom(targetOptions);
    merged.overrideWith(componentOptions);

    List<String> nvrtcArgs = merged.getDownstreamArgs(String("nvrtc"));
    SLANG_CHECK_ABORT(nvrtcArgs.getCount() == 2);
    SLANG_CHECK(nvrtcArgs[0] == "--gpu-architecture=compute_86");
    SLANG_CHECK(nvrtcArgs[1] == "--fmad=false");

    List<String> llvmArgs = merged.getDownstreamArgs(String("llvm"));
    SLANG_CHECK_ABORT(llvmArgs.getCount() == 1);
    SLANG_CHECK(llvmArgs[0] == "--ignore-x-err");
}
