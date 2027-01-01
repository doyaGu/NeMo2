/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
//
//               Look For LAN Server
//
/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
#include "CKAll.h"

#include "VSManager2.h"
#include "VSMConnectionManager2.h"

CKObjectDeclaration *FillBehaviorLookForLANServerDecl();
CKERROR CreateLookForLANServerProto(CKBehaviorPrototype **pproto);
int LookForLANServer(const CKBehaviorContext &behcontext);

CKObjectDeclaration *FillBehaviorLookForLANServerDecl()
{
    CKObjectDeclaration *od = CreateCKObjectDeclaration("Look For LAN Server");
    od->SetDescription("Look For Server On The Local Area Network.");
    od->SetCategory("Network/Server");
    od->SetType(CKDLL_BEHAVIORPROTOTYPE);
    od->SetGuid(CKGUID(0x42CE3333, 0x311E0058));
    od->SetAuthorGuid(VIRTOOLS_GUID);
    od->SetAuthorName("Virtools");
    od->SetVersion(0x00010000);
    od->SetCreationFunction(CreateLookForLANServerProto);
    od->SetCompatibleClassId(CKCID_BEOBJECT);
    return od;
}

CKERROR CreateLookForLANServerProto(CKBehaviorPrototype **pproto)
{
    CKBehaviorPrototype *proto = CreateCKBehaviorPrototype("Look For LAN Server");
    if (!proto)
        return CKERR_OUTOFMEMORY;
    proto->DeclareInput("On");
    proto->DeclareInput("Off");
    proto->DeclareOutput("Out");
    proto->DeclareOutput("Server Found");
    proto->DeclareInParameter("Timeout", CKPGUID_TIME, "0m 5s 0ms");
    proto->DeclareInParameter("Modules", CKPGUID_DATAARRAY);
    proto->DeclareOutParameter("Server Address", CKPGUID_STRING);
    proto->DeclareLocalParameter("", CKPGUID_TIME, "0m 0s 0ms");
    proto->DeclareSetting("Embedded?", CKPGUID_BOOL, "FALSE");

    proto->SetFlags(CK_BEHAVIORPROTOTYPE_NORMAL);
    proto->SetFunction(LookForLANServer);

    *pproto = proto;
    return CK_OK;
}

int LookForLANServer(const CKBehaviorContext &behcontext)
{
    CKBehavior *beh = behcontext.Behavior;
    VSManager2 *manager = VSManager2::GetManager(behcontext.Context);
    float elapsed = 0, timeout = 5000;
    beh->GetInputParameterValue(0, &timeout);
    if (!manager)
        return CKBR_GENERICERROR;
    if (beh->IsInputActive(1))
    {
        beh->ActivateInput(1, FALSE);
        manager->GetDiscoverySocket().Close();
        beh->ActivateOutput(0);
        return CKBR_OK;
    }
    if (beh->IsInputActive(0))
    {
        beh->ActivateInput(0, FALSE);
        CKBOOL embedded = FALSE;
        beh->GetLocalParameterValue(1, &embedded);
        if (!manager->GetDiscoverySocket().Listen("0.0.0.0", 0, true))
        {
            beh->ActivateOutput(0);
            return CKBR_OK;
        }
        VNKMessageWriter query;
        query.Dword(10);
        query.Dword(6);
        query.Word(25);
        manager->GetDiscoverySocket().SendTo(query.data, "255.255.255.255", embedded ? 18023 : 18022);
        manager->GetDiscoverySocket().SendTo(query.data, "225.226.227.228", embedded ? 18023 : 18022);
    }
    else
        beh->GetLocalParameterValue(0, &elapsed);
    VNKByteArray packet;
    XString ip;
    uint16_t port;
    if (manager->GetDiscoverySocket().ReceiveFrom(packet, ip, port))
    {
        VNKMessageReader r(packet);
        if (packet.Size() >= 12 && r.Dword() == packet.Size() && r.Dword() == packet.Size() - 4 && r.Word() == 26)
        {
            XString endpoint = ip.CStr();
            endpoint << ":" << (int)r.Word();
            SetNetworkOutput(beh, 0, endpoint);
            beh->ActivateOutput(1);
        }
    }
    elapsed += behcontext.DeltaTime;
    beh->SetLocalParameterValue(0, &elapsed);
    if (elapsed >= timeout)
    {
        manager->GetDiscoverySocket().Close();
        beh->ActivateOutput(0);
        return CKBR_OK;
    }
    return CKBR_ACTIVATENEXTFRAME;
}
