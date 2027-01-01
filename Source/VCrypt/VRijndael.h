#ifndef VCRYPT_VRIJNDAEL_H
#define VCRYPT_VRIJNDAEL_H

#include "VCrypt.h"

#include <openssl/crypto.h>

class VRijndael : public VCrypt
{
public:
    VRijndael() : m_HasKey(false) {}
    virtual ~VRijndael() { OPENSSL_cleanse(m_Key, sizeof(m_Key)); }
    virtual void SetKey(const char *key)
    {
        m_HasKey = key != NULL;
        OPENSSL_cleanse(m_Key, sizeof(m_Key));
        if (key)
            for (int i = 0; i < BlockSize && key[i]; ++i)
                m_Key[i] = (unsigned char)key[i];
    }

    virtual char *BlockEncrypt(const char *data, int size, int *resultSize)
    {
        return Transform(data, size, resultSize, true, false);
    }
    virtual char *PadEncrypt(const char *data, int size, int *resultSize)
    {
        return Transform(data, size, resultSize, true, true);
    }
    virtual char *BlockDecrypt(const char *data, int size, int *resultSize)
    {
        return Transform(data, size, resultSize, false, false);
    }
    virtual char *PadDecrypt(const char *data, int size, int *resultSize)
    {
        return Transform(data, size, resultSize, false, true);
    }

private:
    enum
    {
        BlockSize = 16
    };
    unsigned char m_Key[BlockSize];
    bool m_HasKey;
    int Process(const unsigned char *input, int size, unsigned char *output, const unsigned char *iv, bool encrypt,
                bool padded);
    char *Transform(const char *data, int size, int *resultSize, bool encrypt, bool padded);
};

#endif
