/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
//
//                 Check Connection
//
/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
#include "CKAll.h"

#include "VSManager2.h"
#include "VSMConnectionManager2.h"

CKObjectDeclaration *FillBehaviorCheckConnectionDecl();
CKERROR CreateCheckConnectionProto(CKBehaviorPrototype **pproto);
int CheckConnection(const CKBehaviorContext &behcontext);

CKObjectDeclaration *FillBehaviorCheckConnectionDecl()
{
    CKObjectDeclaration *od = CreateCKObjectDeclaration("Check Connection");
    od->SetDescription("Check the state of a module connection.");
    od->SetCategory("Network/Server");
    od->SetType(CKDLL_BEHAVIORPROTOTYPE);
    od->SetGuid(CKGUID(0x34F01872, 0x10C14C07));
    od->SetAuthorGuid(VIRTOOLS_GUID);
    od->SetAuthorName("Virtools");
    od->SetVersion(0x00010000);
    od->SetCreationFunction(CreateCheckConnectionProto);
    od->SetCompatibleClassId(CKCID_BEOBJECT);
    return od;
}

CKERROR CreateCheckConnectionProto(CKBehaviorPrototype **pproto)
{
    CKBehaviorPrototype *proto = CreateCKBehaviorPrototype("Check Connection");
    if (!proto)
        return CKERR_OUTOFMEMORY;
    proto->DeclareInput("In");
    proto->DeclareOutput("Out");
    proto->DeclareOutput("Connection Closed");
    proto->DeclareOutput("Error");
    proto->DeclareInParameter("Connection ID", CKPGUID_INT);

    proto->SetFlags(CK_BEHAVIORPROTOTYPE_NORMAL);
    proto->SetFunction(CheckConnection);

    *pproto = proto;
    return CK_OK;
}

int CheckConnection(const CKBehaviorContext &behcontext)
{
    CKBehavior *beh = behcontext.Behavior;
    beh->ActivateInput(0, FALSE);
    unsigned connectionID = 0;
    beh->GetInputParameterValue(0, &connectionID);
    VSManager2 *manager = VSManager2::GetManager(behcontext.Context);
    VSMConnectionManager2 *connection = manager ? manager->GetConnectionManager(connectionID) : NULL;
    beh->ActivateOutput(!manager ? 2 : !connection || connection->m_Phase == VSMConnectionManager2::Closed ? 1 : 0);
    return CKBR_OK;
}
