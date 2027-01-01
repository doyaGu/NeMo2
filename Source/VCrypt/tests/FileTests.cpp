#include "VCrypt.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

static void Check(bool ok, const char *what, int size)
{
    if (!ok)
    {
        fprintf(stderr, "VCrypt %s failed for %d bytes\n", what, size);
        exit(1);
    }
}

static void Write(const char *path, const char *bytes, int size)
{
    FILE *f = fopen(path, "wb");
    Check(f != NULL, "create fixture", size);
    Check(fwrite(bytes, 1, size, f) == (size_t)size, "write fixture", size);
    Check(fclose(f) == 0, "close fixture", size);
}

static void CheckFile(VCrypt *cipher, const char *path, int size, bool generate, bool verify, bool buffer)
{
    const int record = 65536;
    const int padding = size % record ? 16 - size % 16 : 0;
    char *bytes = new char[size + padding + 1];
    for (int i = 0; i < size; ++i)
        bytes[i] = char(i * 37 + (i >> 16) * 13 + size);
    bytes[size] = 0;
    if (generate)
    {
        if (buffer)
        {
            int length = 0;
            char *block = cipher->BlockEncrypt("0123456789abcdef", 16, &length);
            Check(block && length == 16, "select encryption", size);
            VCrypt::DeleteVCryptBuffer(block);
            Check(cipher->FileEncrypt(bytes, size, path) == 1, "buffer encryption", size);
        }
        else
        {
            Write("input.bin", bytes, size);
            Check(cipher->FileEncrypt("input.bin", path) == 1, "file encryption", size);
            std::remove("input.bin");
        }
        Check(std::filesystem::file_size(path) == size_t(16 + size + padding), "ciphertext length", size);
    }
    if (verify)
    {
        // A short tail padded to exactly one record is read back as a full
        // record, including the padding bytes, by both SDK decrypt overloads.
        int expected = size;
        if ((size + padding) % record == 0)
        {
            memset(bytes + size, padding, padding);
            expected += padding;
        }
        int n = -1;
        char *result = cipher->FileDecrypt(path, &n);
        Check(result && n == expected && !memcmp(result, bytes, expected), "memory decryption", size);
        VCrypt::DeleteVCryptBuffer(result);

        Check(cipher->FileDecrypt(path, "output.bin") == 1, "file decryption", size);
        FILE *out = fopen("output.bin", "rb");
        Check(out != NULL, "open result", size);
        char *actual = new char[expected + 1];
        Check(fread(actual, 1, expected + 1, out) == (size_t)expected && !ferror(out), "result length", size);
        Check(!memcmp(actual, bytes, expected), "result contents", size);
        delete[] actual;
        fclose(out);
        std::remove("output.bin");
    }
    delete[] bytes;
}

static void CheckStatus(VCrypt *cipher)
{
    int n = -1;
    Check(cipher->FileEncrypt("missing", "encrypted") == 0, "missing input", 0);
    Check(cipher->FileDecrypt("missing", "plain") == 0, "missing ciphertext", 0);
    Check(!cipher->FileDecrypt("missing", &n) && n == 0, "missing input size", 0);
    Check(cipher->FileEncrypt("", 0, "empty") == 1 && std::filesystem::file_size("empty") == 16, "empty buffer", 0);
    std::remove("empty");
    Check(cipher->FileEncrypt("abc", 3, "buffer") == 0 && !std::filesystem::exists("buffer"), "initial state", 3);
    Write("plain", "hello", 5);
    Check(cipher->FileEncrypt("plain", "encrypted") == 1, "select file encryption", 5);
    Check(cipher->FileEncrypt("abc", 3, "buffer") == 1, "buffer after file encryption", 3);
    char *result = cipher->FileDecrypt("buffer", &n);
    Check(result && n == 3 && !memcmp(result, "abc", 3), "buffer contents", 3);
    VCrypt::DeleteVCryptBuffer(result);
    std::remove("plain");
    std::remove("encrypted");
    std::remove("buffer");
    Check(cipher->FileEncrypt("abc", 3, "buffer") == 0 && !std::filesystem::exists("buffer"), "decrypt state", 3);
    Write("partial", "abcdefghijklmnopq", 17);
    Write("previous", "old", 3);
    Check(cipher->FileDecrypt("partial", "previous") == 0 && std::filesystem::file_size("previous") == 3,
          "preserve destination", 17);
    Check(!cipher->FileDecrypt("partial", &n) && n == 0, "partial record", 17);
    std::remove("partial");
    std::remove("previous");
}

int main(int argc, char **argv)
{
    // The two fixture modes allow the same executable to exchange files with
    // a different implementation of the SDK, without loading both at once.
    bool buffer = argc == 3 && !strcmp(argv[1], "--write-buffers");
    bool write = buffer || (argc == 3 && !strcmp(argv[1], "--write"));
    bool read = argc == 3 && !strcmp(argv[1], "--read");
    if (argc != 1 && !write && !read)
        return 2;
    std::filesystem::path base = std::filesystem::current_path();
    std::filesystem::path dir = base / (argc == 3 ? argv[2] : "vcrypt-files");
    if (write)
        Check(std::filesystem::create_directory(dir), "create exchange directory", 0);
    std::filesystem::path work = base / "vcrypt-work";
    Check(std::filesystem::create_directory(work), "create test directory", 0);
    std::filesystem::current_path(work);
    VCrypt *cipher = VCrypt::CreateVCrypt(VCrypt::Rijndael);
    Check(cipher != NULL, "factory", 0);
    cipher->SetKey("ExampleTestKey23");
    if (argc == 1)
        CheckStatus(cipher);
    int count = 0;
    auto run = [&](int size)
    {
        char name[24];
        snprintf(name, sizeof(name), "%d.vc", size);
        if (argc == 3)
            CheckFile(cipher, (dir / name).string().c_str(), size, !read, !write, buffer);
        else
        {
            CheckFile(cipher, name, size, true, true, false);
            CheckFile(cipher, name, size, true, true, true);
            std::remove(name);
        }
        ++count;
    };
    for (int size = 0; size <= 33; ++size)
        run(size);
    for (int boundary : {65536, 131072})
        for (int offset = -18; offset <= 2; ++offset)
            run(boundary + offset);
    for (int size : {4096, 65552, 98311, 1048576, 1048591})
        run(size);
    VCrypt::DeleteVCrypt(cipher);
    std::filesystem::current_path(base);
    Check(std::filesystem::remove(work), "clean test directory", 0);
    printf("%d file cases passed\n", count);
    return 0;
}
