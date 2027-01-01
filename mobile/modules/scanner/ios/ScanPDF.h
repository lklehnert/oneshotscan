#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool scan_pdf(const char * _Nonnull json);
bool scan_page_jpeg(const char * _Nonnull photo, const char * _Nonnull page, const char * _Nonnull models);
size_t scan_outline(const uint8_t * _Nonnull bgra, size_t width, size_t height, size_t stride,
                    int32_t rotation, float * _Nonnull xy, size_t capacity);
