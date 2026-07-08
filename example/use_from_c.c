#include "c_bindings.h"

#include <stdio.h>

int main(void) {
    int values[] = {1, 2, 3, 4};
    int total = 0;

    printf("version: %s\n", example_version());
    printf("add: %d\n", example_add(2, 3));

    if (example_sum_array(values, 4, &total) == 0) {
        printf("sum: %d\n", total);
    }

    example_calculator *calculator = example_calculator_create(10);
    if (calculator == NULL) {
        return 1;
    }

    printf("calculator: %d\n", example_calculator_add(calculator, 5));
    example_calculator_destroy(calculator);

    return 0;
}
