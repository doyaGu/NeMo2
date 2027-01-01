#include "VSMConnectionManager2.h"
#include "VCrypt.h"
#include "Base64.h"
#include "VSServer2.h"

#include <cstdio>
#include <cstdlib>
#include <thread>
#include <chrono>

static void Check(bool condition, const char *message)
{
    if (!condition)
    {
        fprintf(stderr, "Failure: %s\n", message);
        exit(1);
    }
}

// Original VSUMessage2::WriteChallengeConnectSecured with the test application,
// a synthetic VCrypt block and the MultiUser module. Dual uses command 28.
static const uint8_t Packet[] = {
    0x47, 0,   0, 0,    0x43, 0,    0,    0,    0,    27,   0,    0x44, 0x33, 0x22, 0x11, 1,    2,    3,
    4,    5,   6, 7,    8,    9,    10,   11,   12,   13,   14,   15,   16,   'E',  'x',  'a',  'm',  'p',
    'l',  'e', 0, 0x3e, 0x68, 0xd9, 0xc8, 0xad, 0x2e, 0x8e, 0xcd, 0xd1, 0x5d, 0x7f, 0xf8, 0x2c, 0xad, 0x16,
    0xa5, 0,   0, 0,    3,    0xeb, 0x45, 0x64, 0x3d, 0x78, 0x5b, 0xad, 0x15, 0,    0,    1,    0};

class TestModule : public VSMModule2
{
public:
    virtual CKGUID GetGuid() const { return CKGUID(0x3D6445EB, 0x15AD5B78); }
    virtual const char *GetName() const { return "MultiUser"; }
    virtual unsigned GetVersion() const { return 0x10000; }
    virtual VSMModuleConnection2 *Open(VSMConnection2 &, uint8_t) { return NULL; }
};

class TestLogin : public VSMVCrypt, public VSLoginVerifier2
{
public:
    bool Accept;
    int Calls;
    TestLogin() : Accept(true), Calls(0) {}
    virtual bool GetApplicationKey(const uint8_t application[16], uint8_t key[16])
    {
        if (memcmp(application, Packet + 15, 16))
            return false;
        for (int i = 0; i < 16; ++i)
            key[i] = uint8_t(i + 20);
        return true;
    }

    virtual bool Verify(const uint8_t application[16], const char *login, const uint8_t encrypted[16])
    {
        ++Calls;
        uint8_t key[16];
        if (!GetApplicationKey(application, key) || strcmp(login, "Example"))
            return false;
        VCrypt *cipher = VCrypt::CreateVCrypt(VCrypt::Rijndael);
        Check(cipher != NULL, "create verifier");
        cipher->SetKey((const char *)key);
        int size = 0;
        char *data = cipher->BlockDecrypt((const char *)encrypted, 16, &size);
        const char input[16] = "Sample";
        bool valid = data && size == 16 && !memcmp(data, input, 16);
        VCrypt::DeleteVCryptBuffer(data);
        VCrypt::DeleteVCrypt(cipher);
        return valid && Accept;
    }
};

static void Configure(VSMConnectionManager2 &client, VSMVCrypt &provider, bool dual)
{
    client.m_Login = "Example";
    VNKByteArray data;
    data.Resize(16);
    memcpy(data.Begin(), Packet + 15, 16);
    VNKMessageReader r(data);
    for (int i = 0; i < 4; ++i)
        client.m_Application[i] = r.Dword();
    Check(client.SetVCrypt(provider, dual, "Sample"), "VCrypt provider");
    Check(!client.m_Password.Length(), "password retained");
}

static void CheckPacket(VSMVCrypt &provider, bool dual)
{
    TestModule module;
    VSMConnectionManager2 client;
    Configure(client, provider, dual);
    client.m_Modules.PushBack(&module);
    VNKByteArray packet = VNKWritePacket(client.BuildChallenge(0x11223344));
    uint8_t expected[sizeof(Packet)];
    memcpy(expected, Packet, sizeof(Packet));
    if (dual)
        expected[9] = 28;
    Check(packet.Size() == sizeof(Packet) && !memcmp(packet.Begin(), expected, sizeof(Packet)), "VCrypt message");
}

static void Connect(VSMVCrypt &provider, bool dual, bool accept)
{
    TestLogin verifier;
    verifier.Accept = accept;
    VSServer2 server;
    Check(server.StartVCrypt("127.0.0.1", 0, 2, verifier), "listen");
    VSMConnectionManager2 client;
    Configure(client, provider, dual);
    char address[64];
    sprintf(address, "127.0.0.1:%u", unsigned(server.GetPort()));
    client.m_Hosts.PushBack(XString(address));
    client.TryNextHost();
    while (client.m_Phase < VSMConnectionManager2::Connected && client.m_Timer.Current() < 4000)
    {
        client.Process();
        server.Process();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    Check(verifier.Calls == 1, "verifier call count");
    if (accept)
        Check(client.m_Phase == VSMConnectionManager2::Connected && client.m_Active && client.m_Udp.Valid() == dual,
              "connected");
    else
        Check(client.m_Phase == VSMConnectionManager2::Closed && client.m_Error == 15, "denied");
}

static void Run(VSMVCrypt &provider)
{
    CheckPacket(provider, false);
    CheckPacket(provider, true);
    Connect(provider, false, true);
    Connect(provider, true, true);
    Connect(provider, true, false);
}

// VCrypt reference buffers for the byte sequences below.
static void CheckCipher()
{
    const unsigned char blocks[] = {0x68, 0xd6, 0x73, 0xd7, 0x24, 0x3b, 0x55, 0x04, 0x03, 0xc3, 0x73,
                                    0x47, 0x5a, 0x85, 0x9b, 0xd8, 0x01, 0xb1, 0xfe, 0x98, 0xa1, 0x8a,
                                    0xd9, 0x2f, 0x67, 0xd2, 0x69, 0x9f, 0x79, 0x21, 0x76, 0xf5};
    const unsigned char padded[] = {0x24, 0xd5, 0x99, 0xb7, 0x4b, 0x35, 0x3c, 0xc5, 0x7e, 0xc7, 0x3e, 0xd6,
                                    0x44, 0xcc, 0x6a, 0xdc, 0x15, 0xa8, 0x31, 0x6a, 0xeb, 0xdd, 0xf4, 0x69,
                                    0xa3, 0x4f, 0x19, 0x6f, 0x37, 0xc4, 0xeb, 0x5c, 0x16, 0x13, 0x92, 0x34,
                                    0xb5, 0x38, 0x11, 0x79, 0xd6, 0x41, 0x90, 0x53, 0x31, 0xe4, 0x5d, 0x22};
    char input[256], key[16];
    for (int i = 0; i < 256; ++i)
        input[i] = char(i + 23);
    for (int i = 0; i < 16; ++i)
        key[i] = char(i + 20);
    VCrypt *cipher = VCrypt::CreateVCrypt(VCrypt::Rijndael);
    Check(cipher != NULL, "create cipher");
    int n = 0, m = 0;
    Check(!cipher->BlockEncrypt(input, 16, &n) && !n, "unset key");
    cipher->SetKey(key);
    char *data = cipher->BlockEncrypt(input, 32, &n);
    Check(data && n == 32 && !memcmp(data, blocks, 32), "original raw blocks");
    VCrypt::DeleteVCryptBuffer(data);
    data = cipher->BlockDecrypt((const char *)blocks, sizeof(blocks), &n);
    Check(data && n == 32 && !memcmp(data, input, n), "read original blocks");
    VCrypt::DeleteVCryptBuffer(data);
    data = cipher->PadDecrypt((const char *)padded, sizeof(padded), &n);
    Check(data && n == 17 && !memcmp(data, input, n), "read original padded buffer");
    VCrypt::DeleteVCryptBuffer(data);
    Check(!cipher->BlockEncrypt(input, 17, &n) && !n, "incomplete block");
    Check(!cipher->PadDecrypt(input, 16, &n) && !n, "missing padded data");
    for (int i = 0; i <= 256; ++i)
    {
        data = cipher->PadEncrypt(input, i, &n);
        Check(data && n == (i / 16 + 2) * 16, "padded size");
        char *plain = cipher->PadDecrypt(data, n, &m);
        Check(plain && m == i && !memcmp(plain, input, i), "padded round trip");
        VCrypt::DeleteVCryptBuffer(plain);
        VCrypt::DeleteVCryptBuffer(data);

        unsigned char *encoded = Base64::Encode((const unsigned char *)input, i, &n);
        Check(encoded && n == 4 * ((i + 2) / 3), "Base64 size");
        if (i == 4)
            Check(!strcmp((const char *)encoded, "FxgZGg=="), "original Base64");
        unsigned char *decoded = Base64::Decode(encoded, n, &m);
        Check(decoded && m == i && !memcmp(decoded, input, i), "Base64 round trip");
        Base64::DeleteBuffer(decoded);
        Base64::DeleteBuffer(encoded);
    }
    Check(!Base64::Decode((const unsigned char *)"X=8=", 4, &m) && !m, "Base64 padding");
    // A C string key ends at its first zero. The remaining bytes in the
    // caller's fixed-size application field do not form part of the key.
    const unsigned char shortKeySample[] = {0x58, 0x29, 0xb9, 0x31, 0xc3, 0xca, 0x6e, 0x8d, 0x7b, 0x7a, 0x15,
                                            0xb0, 0x0a, 0x2c, 0x28, 0x3e, 0x39, 0xee, 0xde, 0x95, 0x6d, 0xea,
                                            0xfd, 0x4a, 0xbb, 0xa2, 0x08, 0xd6, 0x5a, 0x25, 0x31, 0x1b};
    for (int i = 0; i < 16; ++i)
        key[i] = char(217 + 13 * i);
    for (int i = 0; i < 7; ++i)
        input[i] = char(21 + 57 * i);
    cipher->SetKey(key);
    data = cipher->PadDecrypt((const char *)shortKeySample, sizeof(shortKeySample), &n);
    Check(data && n == 7 && !memcmp(data, input, n), "original string key");
    VCrypt::DeleteVCryptBuffer(data);
    VCrypt::DeleteVCrypt(cipher);
}

int main()
{
    CheckCipher();
    TestLogin provider;
    Run(provider);
    VSMConnectionManager2 client;
    Check(!client.SetVCrypt(provider, true, "Sample"), "unknown application");
    Configure(client, provider, true);
    client.m_Login = "123456789012345678901234567890123";
    Check(client.SetVCrypt(provider, true, "1234567890123456789"), "long input");
    Check(client.m_Login.Length() == 32, "login length");
    VNKByteArray encrypted;
    encrypted.Resize(16);
    memcpy(encrypted.Begin(), client.m_Encrypted, 16);
    Check(client.SetVCrypt(provider, true, "123456789012345"), "15 byte input");
    Check(!memcmp(encrypted.Begin(), client.m_Encrypted, 16), "password truncation");
    return 0;
}
