#ifndef VSMANAGER2_VSMVCRYPT_H
#define VSMANAGER2_VSMVCRYPT_H

#include <stdint.h>

// The host resolves registered application identifiers to VCrypt key strings of up to 16 bytes.
// VCrypt protects only the password field.
class VSMVCrypt
{
public:
    virtual bool GetApplicationKey(const uint8_t application[16], uint8_t key[16]) = 0;
};
#endif
