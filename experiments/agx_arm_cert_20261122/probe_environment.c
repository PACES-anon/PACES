/* Diagnostic-only calling-thread floating-point environment controls.
 * Never loaded by a production worker. Every alteration is restored by the
 * Python probe's finally clause before running a controller request. */
#include <fenv.h>
#include <stdint.h>
int probe_get_round(void) { return fegetround(); }
int probe_restore_round(int mode) { return fesetround(mode); }
int probe_upward(void) { return fesetround(FE_UPWARD); }
int probe_downward(void) { return fesetround(FE_DOWNWARD); }
int probe_towardzero(void) { return fesetround(FE_TOWARDZERO); }
uint64_t probe_get_fpcr(void) {
#if defined(__aarch64__)
    uint64_t value; __asm__ volatile("mrs %0, fpcr" : "=r"(value)); return value;
#else
    return 0;
#endif
}
void probe_set_fpcr(uint64_t value) {
#if defined(__aarch64__)
    __asm__ volatile("msr fpcr, %0\n\tisb" :: "r"(value) : "memory");
#else
    (void)value;
#endif
}
