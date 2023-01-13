#ifndef BG2_COMPILER_WARNING_MACROS_H
#define BG2_COMPILER_WARNING_MACROS_H

// NOTE: most of this file has been initially extracted from the doctest header

// =============================================================================
// == COMPILER VERSION =========================================================
// =============================================================================

// ideas for the version stuff are taken from here:
// https://github.com/cxxstuff/cxx_detect

#ifdef _MSC_VER
#define BG2_CPLUSPLUS _MSVC_LANG
#else
#define BG2_CPLUSPLUS __cplusplus
#endif

#define BG2_COMPILER(MAJOR, MINOR, PATCH)                                      \
  ((MAJOR)*10000000 + (MINOR)*100000 + (PATCH))

// GCC/Clang and GCC/MSVC are mutually exclusive, but Clang/MSVC are not because
// of clang-cl...
#if defined(_MSC_VER) && defined(_MSC_FULL_VER)
#if _MSC_VER == _MSC_FULL_VER / 10000
#define BG2_MSVC                                                               \
  BG2_COMPILER(_MSC_VER / 100, _MSC_VER % 100, _MSC_FULL_VER % 10000)
#else // MSVC
#define BG2_MSVC                                                               \
  BG2_COMPILER(_MSC_VER / 100, (_MSC_FULL_VER / 100000) % 100,                 \
               _MSC_FULL_VER % 100000)
#endif // MSVC
#endif // MSVC
#if defined(__clang__) && defined(__clang_minor__)
#define BG2_CLANG                                                              \
  BG2_COMPILER(__clang_major__, __clang_minor__, __clang_patchlevel__)
#elif defined(__GNUC__) && defined(__GNUC_MINOR__) &&                          \
    defined(__GNUC_PATCHLEVEL__) && !defined(__INTEL_COMPILER)
#define BG2_GCC BG2_COMPILER(__GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__)
#endif // GCC

#ifndef BG2_MSVC
#define BG2_MSVC 0
#endif // BG2_MSVC
#ifndef BG2_CLANG
#define BG2_CLANG 0
#endif // BG2_CLANG
#ifndef BG2_GCC
#define BG2_GCC 0
#endif // BG2_GCC

// =============================================================================
// == COMPILER WARNINGS HELPERS ================================================
// =============================================================================

#if BG2_CLANG
#define BG2_PRAGMA_TO_STR(x) _Pragma(#x)
#define BG2_CLANG_SUPPRESS_WARNING_PUSH _Pragma("clang diagnostic push")
#define BG2_CLANG_SUPPRESS_WARNING(w)                                          \
  BG2_PRAGMA_TO_STR(clang diagnostic ignored w)
#define BG2_CLANG_SUPPRESS_WARNING_POP _Pragma("clang diagnostic pop")
#define BG2_CLANG_SUPPRESS_WARNING_WITH_PUSH(w)                                \
  BG2_CLANG_SUPPRESS_WARNING_PUSH BG2_CLANG_SUPPRESS_WARNING(w)
#else // BG2_CLANG
#define BG2_CLANG_SUPPRESS_WARNING_PUSH
#define BG2_CLANG_SUPPRESS_WARNING(w)
#define BG2_CLANG_SUPPRESS_WARNING_POP
#define BG2_CLANG_SUPPRESS_WARNING_WITH_PUSH(w)
#endif // BG2_CLANG

#if BG2_GCC
#define BG2_PRAGMA_TO_STR(x) _Pragma(#x)
#define BG2_GCC_SUPPRESS_WARNING_PUSH _Pragma("GCC diagnostic push")
#define BG2_GCC_SUPPRESS_WARNING(w) BG2_PRAGMA_TO_STR(GCC diagnostic ignored w)
#define BG2_GCC_SUPPRESS_WARNING_POP _Pragma("GCC diagnostic pop")
#define BG2_GCC_SUPPRESS_WARNING_WITH_PUSH(w)                                  \
  BG2_GCC_SUPPRESS_WARNING_PUSH BG2_GCC_SUPPRESS_WARNING(w)
#else // BG2_GCC
#define BG2_GCC_SUPPRESS_WARNING_PUSH
#define BG2_GCC_SUPPRESS_WARNING(w)
#define BG2_GCC_SUPPRESS_WARNING_POP
#define BG2_GCC_SUPPRESS_WARNING_WITH_PUSH(w)
#endif // BG2_GCC

#if BG2_MSVC
#define BG2_MSVC_SUPPRESS_WARNING_PUSH __pragma(warning(push))
#define BG2_MSVC_SUPPRESS_WARNING(w) __pragma(warning(disable : w))
#define BG2_MSVC_SUPPRESS_WARNING_POP __pragma(warning(pop))
#define BG2_MSVC_SUPPRESS_WARNING_WITH_PUSH(w)                                 \
  BG2_MSVC_SUPPRESS_WARNING_PUSH BG2_MSVC_SUPPRESS_WARNING(w)
#else // BG2_MSVC
#define BG2_MSVC_SUPPRESS_WARNING_PUSH
#define BG2_MSVC_SUPPRESS_WARNING(w)
#define BG2_MSVC_SUPPRESS_WARNING_POP
#define BG2_MSVC_SUPPRESS_WARNING_WITH_PUSH(w)
#endif // BG2_MSVC

// =============================================================================
// == COMPILER WARNINGS ========================================================
// =============================================================================

// both the header and the implementation suppress all of these,
// so it only makes sense to aggregrate them like so
#define BG2_SUPPRESS_COMMON_WARNINGS_PUSH                                      \
  BG2_CLANG_SUPPRESS_WARNING_PUSH                                              \
  BG2_CLANG_SUPPRESS_WARNING("-Wshadow")                                       \
  BG2_CLANG_SUPPRESS_WARNING("-Wdeprecated-copy")                              \
                                                                               \
  BG2_GCC_SUPPRESS_WARNING_PUSH                                                \
  BG2_GCC_SUPPRESS_WARNING("-Wshadow")                                         \
  BG2_GCC_SUPPRESS_WARNING("-Wdeprecated-copy")                                \
                                                                               \
  BG2_MSVC_SUPPRESS_WARNING_PUSH                                               \
  /* local declaration of <variable> hides previous declaration at <line> of   \
   * <file> */                                                                 \
  BG2_MSVC_SUPPRESS_WARNING(6244)

#define BG2_SUPPRESS_COMMON_WARNINGS_POP                                       \
  BG2_CLANG_SUPPRESS_WARNING_POP                                               \
  BG2_GCC_SUPPRESS_WARNING_POP                                                 \
  BG2_MSVC_SUPPRESS_WARNING_POP

#endif
