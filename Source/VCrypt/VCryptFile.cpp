#include "VRijndael.h"

#include <limits.h>
#include <new>
#include <string.h>
#include <openssl/rand.h>

#ifdef _WIN32
#include <windows.h>
#endif

// The file format stores one IV and starts a new CBC operation for each
// 64 KiB record. Only short records use padding, including on input.
bool VRijndael::Transfer(FILE *source, FILE *destination, char *memory, int capacity, int &written, bool encrypt,
                         const char *data)
{
    written = 0;
    unsigned char iv[BlockSize];
    if (encrypt)
    {
        if (RAND_bytes(iv, BlockSize) != 1 || fwrite(iv, 1, BlockSize, destination) != BlockSize)
            return false;
        if (!source && !capacity)
            return true;
    }
    else if (fread(iv, 1, BlockSize, source) != BlockSize)
        return false;

    const int bufferSize = (source ? 2 : 1) * FileBlockSize + BlockSize;
    unsigned char *input = new (std::nothrow) unsigned char[bufferSize];
    if (!input)
        return false;
    unsigned char *output = source ? input + FileBlockSize : input;
    bool ok = true;
    while (ok)
    {
        const unsigned char *block = input;
        int size;
        if (source)
        {
            size = (int)fread(input, 1, FileBlockSize, source);
            if (ferror(source) || (!encrypt && size % BlockSize))
            {
                ok = false;
                break;
            }
        }
        else
        {
            size = capacity < FileBlockSize ? capacity : FileBlockSize;
            block = (const unsigned char *)data;
            data += size;
            capacity -= size;
        }
        if (!size)
            break;
        int count = Process(block, size, output, iv, encrypt, size < FileBlockSize);
        if (count < 0)
            ok = false;
        else if (destination)
            ok = fwrite(output, 1, count, destination) == (size_t)count;
        else if (count > capacity - written)
            ok = false;
        else
        {
            memcpy(memory + written, output, count);
            written += count;
        }
    }
    OPENSSL_cleanse(input, bufferSize);
    delete[] input;
    return ok;
}

int VRijndael::TransformFile(const char *source, const char *destination, bool encrypt, const char *data, int size)
{
    if (!m_HasKey || !destination || !*destination)
        return 0;
    FILE *input = source ? fopen(source, "rb") : NULL;
    if (source && !input)
        return 0;

    // Publish only after both the transform and the final write succeed.
    size_t length = strlen(destination);
    char *temporary = new (std::nothrow) char[length + 18];
    FILE *output = NULL;
    unsigned char suffix[8];
    if (temporary && RAND_bytes(suffix, sizeof(suffix)) == 1)
    {
        memcpy(temporary, destination, length);
        temporary[length++] = '.';
        const char digits[] = "0123456789abcdef";
        for (int i = 0; i < 8; ++i)
        {
            temporary[length++] = digits[suffix[i] >> 4];
            temporary[length++] = digits[suffix[i] & 15];
        }
        temporary[length] = 0;
        output = fopen(temporary, "wbx");
    }

    int written = 0;
    bool ok = output && Transfer(input, output, NULL, size, written, encrypt, data);
    if (input)
        fclose(input);
    if (output)
    {
        if (fclose(output))
            ok = false;
        if (ok)
        {
#ifdef _WIN32
            ok = MoveFileExA(temporary, destination, MOVEFILE_REPLACE_EXISTING) != 0;
#else
            ok = rename(temporary, destination) == 0;
#endif
        }
        if (!ok)
            remove(temporary);
    }
    delete[] temporary;
    if (ok && source)
        m_Encrypting = encrypt;
    return ok ? 1 : 0;
}

int VRijndael::FileEncrypt(const char *source, const char *destination)
{
    return source ? TransformFile(source, destination, true) : 0;
}

int VRijndael::FileEncrypt(const char *data, int size, const char *destination)
{
    // The SDK accepts nonempty buffers only after an encryption operation.
    // Use the file writer so each record can be read with the IV in this file.
    if (!data || size < 0 || (size && !m_Encrypting))
        return 0;
    return TransformFile(NULL, destination, true, data, size);
}

int VRijndael::FileDecrypt(const char *source, const char *destination)
{
    return source ? TransformFile(source, destination, false) : 0;
}

char *VRijndael::FileDecrypt(const char *source, int *resultSize)
{
    if (resultSize)
        *resultSize = 0;
    if (!m_HasKey || !source)
        return NULL;
    FILE *input = fopen(source, "rb");
    if (!input)
        return NULL;
    long size = fseek(input, 0, SEEK_END) == 0 ? ftell(input) : -1;
    if (size < BlockSize || size % BlockSize || size - BlockSize > INT_MAX || fseek(input, 0, SEEK_SET))
    {
        fclose(input);
        return NULL;
    }
    int capacity = (int)(size - BlockSize);
    char *result = new (std::nothrow) char[(size_t)capacity + 1];
    int written = 0;
    bool ok = result && Transfer(input, NULL, result, capacity, written, false);
    fclose(input);
    if (!ok)
    {
        if (result)
            OPENSSL_cleanse(result, written);
        delete[] result;
        return NULL;
    }
    m_Encrypting = false;
    result[written] = 0;
    if (resultSize)
        *resultSize = written;
    return result;
}
