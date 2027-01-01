/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
//
//                Is Embedded Server Running
//
/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
#include "CKAll.h"

#include "VSEmbeddedManager.h"

CKObjectDeclaration *FillBehaviorIsEmbeddedServerRunningDecl();
CKERROR CreateIsEmbeddedServerRunningProto(CKBehaviorPrototype **pproto);
int IsEmbeddedServerRunning(const CKBehaviorContext &behcontext);

CKObjectDeclaration *FillBehaviorIsEmbeddedServerRunningDecl()
{
    CKObjectDeclaration *od = CreateCKObjectDeclaration("Is Embedded Server Running");
    od->SetDescription("Check if an embedded server is running.");
    od->SetCategory("Network/Embedded Server");
    od->SetType(CKDLL_BEHAVIORPROTOTYPE);
    od->SetGuid(CKGUID(0x598F4E50, 0x694A6B9B));
    od->SetAuthorGuid(VIRTOOLS_GUID);
    od->SetAuthorName("Virtools");
    od->SetVersion(0x00010000);
    od->SetCreationFunction(CreateIsEmbeddedServerRunningProto);
    od->SetCompatibleClassId(CKCID_BEOBJECT);
    return od;
}

CKERROR CreateIsEmbeddedServerRunningProto(CKBehaviorPrototype **pproto)
{
    CKBehaviorPrototype *proto = CreateCKBehaviorPrototype("Is Embedded Server Running");
    if (!proto)
        return CKERR_OUTOFMEMORY;
    proto->DeclareInput("In");
    proto->DeclareOutput("True");
    proto->DeclareOutput("False");

    proto->SetFlags(CK_BEHAVIORPROTOTYPE_NORMAL);
    proto->SetFunction(IsEmbeddedServerRunning);

    *pproto = proto;
    return CK_OK;
}

int IsEmbeddedServerRunning(const CKBehaviorContext &behcontext)
{
    CKBehavior *beh = behcontext.Behavior;
    VSEmbeddedManager *manager = VSEmbeddedManager::GetManager(behcontext.Context);
    if (!manager)
    {
        return CKBR_GENERICERROR;
    }
    beh->ActivateInput(0, FALSE);
    beh->ActivateOutput(manager->GetServer().Running() ? 0 : 1);
    return CKBR_OK;
}
