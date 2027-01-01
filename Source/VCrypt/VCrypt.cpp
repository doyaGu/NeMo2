#include "VRijndael.h"

#include <limits.h>
#include <new>
#include <string.h>
#include <openssl/evp.h>
#include <openssl/rand.h>

int VRijndael::Process(const unsigned char *input, int size, unsigned char *output, const unsigned char *iv,
                       bool encrypt, bool padded)
{
    EVP_CIPHER_CTX *context = EVP_CIPHER_CTX_new();
    int count = 0, tail = 0;
    bool ok = context && EVP_CipherInit_ex(context, EVP_aes_128_cbc(), NULL, m_Key, iv, encrypt) == 1 &&
              EVP_CIPHER_CTX_set_padding(context, padded) == 1 &&
              EVP_CipherUpdate(context, output, &count, input, size) == 1 &&
              EVP_CipherFinal_ex(context, output + count, &tail) == 1;
    EVP_CIPHER_CTX_free(context);
    return ok ? count + tail : -1;
}

char *VRijndael::Transform(const char *data, int size, int *resultSize, bool encrypt, bool padded)
{
    if (resultSize)
        *resultSize = 0;
    if (!m_HasKey || !data || size < 0 || size > INT_MAX - 2 * BlockSize - 1)
        return NULL;
    if ((!encrypt || !padded) && (!size || size % BlockSize))
        return NULL;

    // VS uses raw blocks for its fixed-size fields. Padded buffers carry
    // the IV in front of the CBC ciphertext, including a full final block.
    unsigned char iv[BlockSize] = {};
    const unsigned char *input = (const unsigned char *)data;
    int prefix = 0;
    if (padded)
    {
        if (encrypt)
        {
            if (RAND_bytes(iv, BlockSize) != 1)
                return NULL;
            prefix = BlockSize;
        }
        else
        {
            if (size < 2 * BlockSize)
                return NULL;
            memcpy(iv, input, BlockSize);
            input += BlockSize;
            size -= BlockSize;
        }
    }

    int capacity = prefix + size + BlockSize + 1;
    char *result = new (std::nothrow) char[capacity];
    if (!result)
        return NULL;
    if (prefix)
        memcpy(result, iv, BlockSize);
    unsigned char *output = (unsigned char *)(result + prefix);
    int count = Process(input, size, output, iv, encrypt, padded);
    if (count < 0)
    {
        OPENSSL_cleanse(result, capacity);
        delete[] result;
        return NULL;
    }
    m_Encrypting = encrypt;
    count += prefix;
    result[count] = 0;
    if (resultSize)
        *resultSize = count;
    return result;
}

VCrypt::~VCrypt() {}

VCrypt *VCrypt::CreateVCrypt(int type)
{
    return type == Rijndael ? new (std::nothrow) VRijndael : NULL;
}

void VCrypt::DeleteVCrypt(VCrypt *cipher)
{
    delete cipher;
}

void VCrypt::DeleteVCryptBuffer(char *buffer)
{
    delete[] buffer;
}
