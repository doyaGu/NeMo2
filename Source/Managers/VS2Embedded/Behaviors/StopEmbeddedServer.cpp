/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
//
//                Stop Embedded Server
//
/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
#include "CKAll.h"

#include "VSEmbeddedManager.h"

CKObjectDeclaration *FillBehaviorStopEmbeddedServerDecl();
CKERROR CreateStopEmbeddedServerProto(CKBehaviorPrototype **pproto);
int StopEmbeddedServer(const CKBehaviorContext &behcontext);

CKObjectDeclaration *FillBehaviorStopEmbeddedServerDecl()
{
    CKObjectDeclaration *od = CreateCKObjectDeclaration("Stop Embedded Server");
    od->SetDescription("Stop an embedded server.");
    od->SetCategory("Network/Embedded Server");
    od->SetType(CKDLL_BEHAVIORPROTOTYPE);
    od->SetGuid(CKGUID(0x72AC2009, 0x40627DDE));
    od->SetAuthorGuid(VIRTOOLS_GUID);
    od->SetAuthorName("Virtools");
    od->SetVersion(0x00010000);
    od->SetCreationFunction(CreateStopEmbeddedServerProto);
    od->SetCompatibleClassId(CKCID_BEOBJECT);
    return od;
}

CKERROR CreateStopEmbeddedServerProto(CKBehaviorPrototype **pproto)
{
    CKBehaviorPrototype *proto = CreateCKBehaviorPrototype("Stop Embedded Server");
    if (!proto)
        return CKERR_OUTOFMEMORY;
    proto->DeclareInput("Stop");
    proto->DeclareOutput("Stopped");

    proto->SetFlags(CK_BEHAVIORPROTOTYPE_NORMAL);
    proto->SetFunction(StopEmbeddedServer);

    *pproto = proto;
    return CK_OK;
}

int StopEmbeddedServer(const CKBehaviorContext &behcontext)
{
    CKBehavior *beh = behcontext.Behavior;
    VSEmbeddedManager *manager = VSEmbeddedManager::GetManager(behcontext.Context);
    if (!manager)
    {
        return CKBR_GENERICERROR;
    }
    beh->ActivateInput(0, FALSE);
    manager->GetServer().Stop();
    beh->ActivateOutput(0);
    return CKBR_OK;
}
