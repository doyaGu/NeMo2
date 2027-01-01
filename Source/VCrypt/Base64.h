#ifndef VCRYPT_BASE64_H
#define VCRYPT_BASE64_H

#include "VCrypt.h"

class Base64
{
public:
    VCRYPT_API static unsigned char *Encode(const unsigned char *data, int size, int *resultSize);
    VCRYPT_API static unsigned char *Decode(const unsigned char *data, int size, int *resultSize);
    VCRYPT_API static void DeleteBuffer(unsigned char *buffer);
};

#endif
