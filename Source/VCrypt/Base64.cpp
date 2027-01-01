#include "Base64.h"

#include <limits.h>
#include <new>
#include <openssl/evp.h>

unsigned char *Base64::Encode(const unsigned char *data, int size, int *resultSize)
{
    if (resultSize)
        *resultSize = 0;
    if (!data || size < 0 || size > (INT_MAX / 4) * 3)
        return NULL;
    int count = 4 * ((size + 2) / 3);
    unsigned char *result = new (std::nothrow) unsigned char[count + 1];
    if (!result)
        return NULL;
    if (EVP_EncodeBlock(result, data, size) != count)
    {
        delete[] result;
        return NULL;
    }
    result[count] = 0;
    if (resultSize)
        *resultSize = count;
    return result;
}

unsigned char *Base64::Decode(const unsigned char *data, int size, int *resultSize)
{
    if (resultSize)
        *resultSize = 0;
    if (!data || size < 0 || size % 4)
        return NULL;
    int padding = 0;
    if (size && data[size - 1] == '=')
        padding = data[size - 2] == '=' ? 2 : 1;
    for (int i = 0; i < size - padding; ++i)
    {
        unsigned char c = data[i];
        if (!(c >= 'A' && c <= 'Z') && !(c >= 'a' && c <= 'z') && !(c >= '0' && c <= '9') && c != '+' && c != '/')
            return NULL;
    }
    int count = size / 4 * 3;
    unsigned char *result = new (std::nothrow) unsigned char[count + 1];
    if (!result)
        return NULL;
    if (size && EVP_DecodeBlock(result, data, size) != count)
    {
        delete[] result;
        return NULL;
    }
    count -= padding;
    result[count] = 0;
    if (resultSize)
        *resultSize = count;
    return result;
}

void Base64::DeleteBuffer(unsigned char *buffer)
{
    delete[] buffer;
}
