/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
//
//              Disconnect From Server
//
/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
#include "CKAll.h"

#include "VSManager2.h"
#include "VSMConnectionManager2.h"

CKObjectDeclaration *FillBehaviorDisconnectFromServerDecl();
CKERROR CreateDisconnectFromServerProto(CKBehaviorPrototype **pproto);
int DisconnectFromServer(const CKBehaviorContext &behcontext);

CKObjectDeclaration *FillBehaviorDisconnectFromServerDecl()
{
    CKObjectDeclaration *od = CreateCKObjectDeclaration("Disconnect From Server");
    od->SetDescription("Disconnect from the server.");
    od->SetCategory("Network/Server");
    od->SetType(CKDLL_BEHAVIORPROTOTYPE);
    od->SetGuid(CKGUID(0x5C5D0EE8, 0x6A9004D6));
    od->SetAuthorGuid(VIRTOOLS_GUID);
    od->SetAuthorName("Virtools");
    od->SetVersion(0x00010000);
    od->SetCreationFunction(CreateDisconnectFromServerProto);
    od->SetCompatibleClassId(CKCID_BEOBJECT);
    return od;
}

CKERROR CreateDisconnectFromServerProto(CKBehaviorPrototype **pproto)
{
    CKBehaviorPrototype *proto = CreateCKBehaviorPrototype("Disconnect From Server");
    if (!proto)
        return CKERR_OUTOFMEMORY;
    proto->DeclareInput("Disconnect");
    proto->DeclareOutput("Disconnected");
    proto->DeclareInParameter("Connection ID", CKPGUID_INT);

    proto->SetFlags(CK_BEHAVIORPROTOTYPE_NORMAL);
    proto->SetFunction(DisconnectFromServer);

    *pproto = proto;
    return CK_OK;
}

int DisconnectFromServer(const CKBehaviorContext &behcontext)
{
    CKBehavior *beh = behcontext.Behavior;
    beh->ActivateInput(0, FALSE);
    unsigned connectionID = 0;
    beh->GetInputParameterValue(0, &connectionID);
    VSManager2 *manager = VSManager2::GetManager(behcontext.Context);
    if (manager)
        manager->DisconnectConnectionManager(connectionID);
    beh->ActivateOutput(0);
    return CKBR_OK;
}
