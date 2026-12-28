/* For llama-bench, which times with std::chrono::high_resolution_clock. That is
 * the wall clock in libstdc++, and the time service may step it in the middle of
 * a run. Preloaded, this answers wall-clock reads with the monotonic clock that
 * nothing adjusts. Its dates are then wrong; its durations are right. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <time.h>

int clock_gettime(clockid_t clock, struct timespec* out) {
    static int (*real)(clockid_t, struct timespec*);
    if (!real) {
        *(void**)&real = dlsym(RTLD_NEXT, "clock_gettime");
    }
    return real(clock == CLOCK_REALTIME ? CLOCK_MONOTONIC_RAW : clock, out);
}
