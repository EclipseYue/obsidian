#ifndef EXAMPLE_C_BINDINGS_H
#define EXAMPLE_C_BINDINGS_H

#include <stddef.h>

#if defined(_WIN32)
#define EXAMPLE_API __declspec(dllexport)
#else
#define EXAMPLE_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct example_calculator example_calculator;

EXAMPLE_API example_calculator *example_calculator_create(int initial_value);
EXAMPLE_API void example_calculator_destroy(example_calculator *calculator);

EXAMPLE_API int example_add(int left, int right);
EXAMPLE_API int example_calculator_add(example_calculator *calculator, int value);
EXAMPLE_API int example_sum_array(const int *values, size_t length, int *result);
EXAMPLE_API const char *example_version(void);

#ifdef __cplusplus
}
#endif

#endif
