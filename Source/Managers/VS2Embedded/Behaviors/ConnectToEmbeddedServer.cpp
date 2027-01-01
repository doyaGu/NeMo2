/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
//
//                Connect To Embedded Server
//
/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
#include "CKAll.h"

#include "VSManager2.h"
#include "VSMConnectionManager2.h"

CKObjectDeclaration *FillBehaviorConnectToEmbeddedServerDecl();
CKERROR CreateConnectToEmbeddedServerProto(CKBehaviorPrototype **pproto);
int ConnectToEmbeddedServer(const CKBehaviorContext &behcontext);
CKERROR ConnectToEmbeddedServerCallBack(const CKBehaviorContext &behcontext);

CKObjectDeclaration *FillBehaviorConnectToEmbeddedServerDecl()
{
    CKObjectDeclaration *od = CreateCKObjectDeclaration("Connect To Embedded Server");
    od->SetDescription("Connects the current composition to an embedded server.");
    od->SetCategory("Network/Embedded Server");
    od->SetType(CKDLL_BEHAVIORPROTOTYPE);
    od->SetGuid(CKGUID(0x20715D06, 0x19FB656C));
    od->SetAuthorGuid(VIRTOOLS_GUID);
    od->SetAuthorName("Virtools");
    od->SetVersion(0x00010000);
    od->SetCreationFunction(CreateConnectToEmbeddedServerProto);
    od->SetCompatibleClassId(CKCID_BEOBJECT);
    return od;
}

CKERROR CreateConnectToEmbeddedServerProto(CKBehaviorPrototype **pproto)
{
    CKBehaviorPrototype *proto = CreateCKBehaviorPrototype("Connect To Embedded Server");
    if (!proto)
        return CKERR_OUTOFMEMORY;
    proto->DeclareInput("Connect");
    proto->DeclareOutput("Connected");
    proto->DeclareOutput("Waiting For Answer");
    proto->DeclareOutput("Timeout");
    proto->DeclareOutput("Error");
    proto->DeclareOutput("Connection In Use");
    proto->DeclareInParameter("Host", CKPGUID_STRING);
    proto->DeclareOutParameter("Connection ID", CKPGUID_INT, "0");
    proto->DeclareOutParameter("Host", CKPGUID_STRING);
    proto->DeclareOutParameter("Port", CKPGUID_INT);
    proto->DeclareOutParameter("Error", CKPGUID_NETWORKERROR, "0");
    proto->DeclareOutParameter("Client ID", CKPGUID_INT, "0");
    proto->DeclareSetting("Connection Timeout", CKPGUID_INT, "10000");

    proto->SetFlags(CK_BEHAVIORPROTOTYPE_NORMAL);
    proto->SetFunction(ConnectToEmbeddedServer);
    proto->SetBehaviorCallbackFct(ConnectToEmbeddedServerCallBack);

    *pproto = proto;
    return CK_OK;
}

CKERROR ConnectToEmbeddedServerCallBack(const CKBehaviorContext &behcontext)
{
    if (behcontext.CallbackMessage == CKM_BEHAVIORRESET || behcontext.CallbackMessage == CKM_BEHAVIORLOAD ||
        behcontext.CallbackMessage == CKM_BEHAVIORATTACH)
    {
        CKBehavior *beh = behcontext.Behavior;
        SetNetworkOutput(beh, 0, 0);
        SetNetworkOutput(beh, 1, XString());
        SetNetworkOutput(beh, 2, 0);
        SetNetworkOutput(beh, 3, 0);
        SetNetworkOutput(beh, 4, 0);
    }
    return CK_OK;
}

int ConnectToEmbeddedServer(const CKBehaviorContext &behcontext)
{
    VSManager2 *manager = (VSManager2 *)behcontext.Context->GetManagerByGuid(VSMANAGER_GUID);
    if (!manager)
    {
        SetNetworkOutput(behcontext.Behavior, 3, 1);
        behcontext.Behavior->ActivateOutput(3);
        return CKBR_GENERICERROR;
    }
    return manager->Connect(behcontext, TRUE);
}
