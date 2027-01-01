#include "CKAll.h"

#include "VSManager2.h"
#include "VSMConnectionManager2.h"

#include <cstdio>

static int ServerGuidString(CKParameter *p, char *text, CKBOOL read)
{
    unsigned v[4] = {};
    if (read)
    {
        if (text)
            sscanf(text, "%x,%x,%x,%x", v, v + 1, v + 2, v + 3);
        p->SetValue(v, sizeof(v));
        return 0;
    }
    p->GetValue(v);
    char s[64];
    int len = sprintf(s, "%x,%x,%x,%x", v[0], v[1], v[2], v[3]);
    if (text)
        strcpy(text, s);
    return len + 1;
}

static CKERROR RegisterNetworkTypes(CKContext *ctx)
{
    CKParameterManager *pm = ctx->GetParameterManager();
    CKParameterTypeDesc d;
    d.TypeName = "Server Guid";
    d.Guid = CKPGUID_SERVERGUID;
    d.DefaultSize = 16;
    d.StringFunction = ServerGuidString;
    pm->RegisterParameterType(&d);
    pm->RegisterNewEnum(CKPGUID_NETWORKMODULE, "Network Module", "None=0");
    return pm->RegisterNewEnum(
        CKPGUID_NETWORKERROR, "Network Error",
        "OK=0,Manager Null=1,Invalid Connection=2,Connection Null=3,Invalid Host=4,Internal Error=5,Connection "
        "Error=6,Bad Version=7,Server Full=8,Bad Module=9,Unauthorized Address=10,Unknown Login=11,Wrong "
        "Password=12,Proxy Error=13,Unknown Composition=14,Client Denied By Server=15,Timeout=16");
}

static CKERROR ReleaseNetworkTypes(CKContext *ctx)
{
    CKParameterManager *pm = ctx->GetParameterManager();
    pm->UnRegisterParameterType(CKPGUID_NETWORKERROR);
    pm->UnRegisterParameterType(CKPGUID_NETWORKMODULE);
    pm->UnRegisterParameterType(CKPGUID_SERVERGUID);
    return CK_OK;
}

static CKERROR InitInstance(CKContext *c)
{
    new VSManager2(c);
    return CK_OK;
}

static CKERROR ExitInstance(CKContext *c)
{
    delete VSManager2::GetManager(c);
    return CK_OK;
}
#ifdef CK_LIB
#define CKGetPluginInfoCount CKGet_VSManager2_PluginInfoCount
#define CKGetPluginInfo CKGet_VSManager2_PluginInfo
#define RegisterBehaviorDeclarations Register_VSManager2_BehaviorDeclarations
#endif
PLUGIN_EXPORT int CKGetPluginInfoCount()
{
    return 2;
}
PLUGIN_EXPORT CKPluginInfo *CKGetPluginInfo(int index)
{
    static CKPluginInfo plugins[2];
    if (index < 0 || index >= 2)
        return NULL;
    CKPluginInfo &p = plugins[index];
    p.m_Author = "Virtools";
    p.m_Extension = "";
    p.m_Summary = "Virtools Server";
    p.m_Version = 1;
    p.m_Type = index ? CKPLUGIN_MANAGER_DLL : CKPLUGIN_BEHAVIOR_DLL;
    p.m_GUID = index ? VSMANAGER_GUID : CKGUID(0x09C420B8, 0x3D660518);
    p.m_Description = index ? "Network Manager for Virtools Server" : "Network Building Blocks for Virtools Server";
    p.m_InitInstanceFct = index ? InitInstance : RegisterNetworkTypes;
    p.m_ExitInstanceFct = index ? ExitInstance : ReleaseNetworkTypes;
    return &p;
}

PLUGIN_EXPORT void RegisterBehaviorDeclarations(XObjectDeclarationArray *reg);

void RegisterBehaviorDeclarations(XObjectDeclarationArray *reg)
{
    RegisterBehavior(reg, FillBehaviorConnectToServerDecl);
    RegisterBehavior(reg, FillBehaviorConnectToServerSecuredDecl);
    RegisterBehavior(reg, FillBehaviorPingDecl);
    RegisterBehavior(reg, FillBehaviorCheckConnectionDecl);
    RegisterBehavior(reg, FillBehaviorGetLocalHostDecl);
    RegisterBehavior(reg, FillBehaviorDisconnectFromServerDecl);
    RegisterBehavior(reg, FillBehaviorLookForLANServerDecl);
    RegisterBehavior(reg, FillBehaviorGetNetworkTrafficDecl);
    RegisterBehavior(reg, FillBehaviorSimulateLatencyDecl);
}
