#include "signal.h"

volatile sig_atomic_t interrupted = 0;

void signal_handler(int) { interrupted = 1; }
