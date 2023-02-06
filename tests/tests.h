#define DOCTEST_CONFIG_NO_SHORT_MACRO_NAMES
#include "doctest.h"

#include "src/settings.h"

// this global Settings instance can be used by all tests after including
// common_settings.h; this e.g. allows to set the verbosity from the command
// line and ensure that this is applied throughout all tests
extern Settings settings;
