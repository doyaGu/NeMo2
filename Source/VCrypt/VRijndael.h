#ifndef VCRYPT_VRIJNDAEL_H
#define VCRYPT_VRIJNDAEL_H

#include "VCrypt.h"

#include <stdio.h>
#include <openssl/crypto.h>

class VRijndael : public VCrypt
{
public:
    VRijndael() : m_HasKey(false), m_Encrypting(false) {}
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

    virtual int FileEncrypt(const char *source, const char *destination);
    virtual int FileEncrypt(const char *data, int size, const char *destination);
    virtual int FileDecrypt(const char *source, const char *destination);
    virtual char *FileDecrypt(const char *source, int *resultSize);

private:
    enum
    {
        BlockSize = 16,
        FileBlockSize = 65536
    };
    unsigned char m_Key[BlockSize];
    bool m_HasKey;
    bool m_Encrypting;
    int Process(const unsigned char *input, int size, unsigned char *output, const unsigned char *iv, bool encrypt,
                bool padded);
    int TransformFile(const char *source, const char *destination, bool encrypt, const char *data = NULL,
                      int size = 0);
    bool Transfer(FILE *source, FILE *destination, char *memory, int capacity, int &written, bool encrypt,
                  const char *data = NULL);
    char *Transform(const char *data, int size, int *resultSize, bool encrypt, bool padded);
};

#endif
