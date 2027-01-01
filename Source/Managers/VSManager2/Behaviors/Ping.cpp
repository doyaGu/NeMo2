/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
//
//                       Ping
//
/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
#include "CKAll.h"

#include "VSManager2.h"
#include "VSMConnectionManager2.h"

CKObjectDeclaration *FillBehaviorPingDecl();
CKERROR CreatePingProto(CKBehaviorPrototype **pproto);
int Ping(const CKBehaviorContext &behcontext);

CKObjectDeclaration *FillBehaviorPingDecl()
{
    CKObjectDeclaration *od = CreateCKObjectDeclaration("Ping");
    od->SetDescription("ping server.");
    od->SetCategory("Network/Server");
    od->SetType(CKDLL_BEHAVIORPROTOTYPE);
    od->SetGuid(CKGUID(0x7B967584, 0x2DD924BF));
    od->SetAuthorGuid(VIRTOOLS_GUID);
    od->SetAuthorName("Virtools");
    od->SetVersion(0x00010000);
    od->SetCreationFunction(CreatePingProto);
    od->SetCompatibleClassId(CKCID_BEOBJECT);
    return od;
}

CKERROR CreatePingProto(CKBehaviorPrototype **pproto)
{
    CKBehaviorPrototype *proto = CreateCKBehaviorPrototype("Ping");
    if (!proto)
        return CKERR_OUTOFMEMORY;
    proto->DeclareInput("On");
    proto->DeclareInput("Off");
    proto->DeclareOutput("Exit On");
    proto->DeclareOutput("Exit Off");
    proto->DeclareOutput("Ping");
    proto->DeclareOutput("Error");
    proto->DeclareInParameter("Connection ID", CKPGUID_INT);
    proto->DeclareInParameter("Timer", CKPGUID_FLOAT, "60000");
    proto->DeclareOutParameter("Ping", CKPGUID_FLOAT);

    proto->SetFlags(CK_BEHAVIORPROTOTYPE_NORMAL);
    proto->SetFunction(Ping);

    *pproto = proto;
    return CK_OK;
}

int Ping(const CKBehaviorContext &behcontext)
{
    CKBehavior *beh = behcontext.Behavior;
    unsigned connectionID = 0;
    beh->GetInputParameterValue(0, &connectionID);
    VSManager2 *manager = VSManager2::GetManager(behcontext.Context);
    VSMConnectionManager2 *connection = manager ? manager->GetConnectionManager(connectionID) : NULL;
    if (beh->IsInputActive(1))
    {
        beh->ActivateInput(1, FALSE);
        beh->ActivateOutput(1);
        return CKBR_OK;
    }
    bool start = beh->IsInputActive(0) != 0;
    beh->ActivateInput(0, FALSE);
    if (!connection || connection->m_Phase != VSMConnectionManager2::Connected)
    {
        beh->ActivateOutput(3);
        return CKBR_OK;
    }
    if (start)
        beh->ActivateOutput(0);
    if (connection->m_Ping >= 0)
    {
        beh->SetOutputParameterValue(0, &connection->m_Ping);
        connection->m_Ping = -1;
        beh->ActivateOutput(2);
    }
    float timer = 60000;
    beh->GetInputParameterValue(1, &timer);
    if (start || connection->m_Probe.Current() >= timer)
    {
        connection->m_Probe.Reset();
        connection->m_Pinging = true;
        connection->Send(0, 17, VNKByteArray());
    }
    return CKBR_ACTIVATENEXTFRAME;
}
