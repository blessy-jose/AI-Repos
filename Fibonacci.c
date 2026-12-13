#include <stdio.h>

// Function to compute the nth Fibonacci number iteratively
unsigned long long fibonacci(unsigned int n) {
    if (n == 0) return 0;
    if (n == 1) return 1;
    unsigned long long a = 0, b = 1, c;
    for (unsigned int i = 2; i <= n; ++i) {
        c = a + b;
        a = b;
        b = c;
    }
    return b;
}

int main() {
    unsigned int n;
    printf("Enter the term number (n) to compute Fibonacci: ");
    if (scanf("%u", &n) != 1) {
        printf("Invalid input.\n");
        return 1;
    }
    unsigned long long result = fibonacci(n);
    printf("Fibonacci term %u is %llu\n", n, result);
    return 0;
}
