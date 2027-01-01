#ifndef VCRYPT_VCRYPT_H
#define VCRYPT_VCRYPT_H

#if defined(_WIN32) && !defined(VCRYPT_STATIC)
#ifdef VCRYPT_EXPORTS
#define VCRYPT_API __declspec(dllexport)
#else
#define VCRYPT_API __declspec(dllimport)
#endif
#else
#define VCRYPT_API
#endif

class VCrypt
{
public:
    enum CryptType
    {
        Rijndael = 0
    };

    VCRYPT_API static VCrypt *CreateVCrypt(int type);
    VCRYPT_API static void DeleteVCrypt(VCrypt *cipher);
    VCRYPT_API static void DeleteVCryptBuffer(char *buffer);

    VCRYPT_API virtual ~VCrypt();
    // The SDK accepts a zero-terminated key up to 16 bytes, padded with zeros.
    virtual void SetKey(const char *key) = 0;
    virtual char *BlockEncrypt(const char *data, int size, int *resultSize) = 0;
    virtual char *PadEncrypt(const char *data, int size, int *resultSize) = 0;
    virtual char *BlockDecrypt(const char *data, int size, int *resultSize) = 0;
    virtual char *PadDecrypt(const char *data, int size, int *resultSize) = 0;

    virtual int FileEncrypt(const char *source, const char *destination) = 0;
    // Nonempty buffers require a preceding encryption on the same object.
    virtual int FileEncrypt(const char *data, int size, const char *destination) = 0;
    virtual int FileDecrypt(const char *source, const char *destination) = 0;
    virtual char *FileDecrypt(const char *source, int *resultSize) = 0;

protected:
    VCrypt() {}

private:
    VCrypt(const VCrypt &);
    VCrypt &operator=(const VCrypt &);
};

#endif
