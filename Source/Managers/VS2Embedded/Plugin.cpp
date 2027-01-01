#include "VSEmbeddedManager.h"

static CKERROR InitInstance(CKContext *c)
{
    new VSEmbeddedManager(c);
    return CK_OK;
}

static CKERROR ExitInstance(CKContext *c)
{
    delete VSEmbeddedManager::GetManager(c);
    return CK_OK;
}
#ifdef CK_LIB
#define CKGetPluginInfoCount CKGet_VS2Embedded_PluginInfoCount
#define CKGetPluginInfo CKGet_VS2Embedded_PluginInfo
#define RegisterBehaviorDeclarations Register_VS2Embedded_BehaviorDeclarations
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
    p.m_Summary = index ? "Virtools Embedded Server Manager" : "Virtools Embedded Server";
    p.m_Version = 1;
    p.m_Type = index ? CKPLUGIN_MANAGER_DLL : CKPLUGIN_BEHAVIOR_DLL;
    p.m_GUID = index ? VSEMBEDDED_GUID : CKGUID(0x35D16825, 0x13587671);
    p.m_Description =
        index ? "Embedded Server Manager for Virtools Server" : "Building Blocks for Virtools Embedded Server";
    p.m_InitInstanceFct = index ? InitInstance : NULL;
    p.m_ExitInstanceFct = index ? ExitInstance : NULL;
    return &p;
}

PLUGIN_EXPORT void RegisterBehaviorDeclarations(XObjectDeclarationArray *reg);

void RegisterBehaviorDeclarations(XObjectDeclarationArray *reg)
{
    RegisterBehavior(reg, FillBehaviorStartEmbeddedServerDecl);
    RegisterBehavior(reg, FillBehaviorStopEmbeddedServerDecl);
    RegisterBehavior(reg, FillBehaviorIsEmbeddedServerRunningDecl);
    RegisterBehavior(reg, FillBehaviorGetNetworkInterfacesDecl);
    RegisterBehavior(reg, FillBehaviorConnectToEmbeddedServerDecl);
}
