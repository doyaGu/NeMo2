/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
//
//                Get Network Interfaces
//
/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
#include "CKAll.h"

#include "VSEmbeddedManager.h"

CKObjectDeclaration *FillBehaviorGetNetworkInterfacesDecl();
CKERROR CreateGetNetworkInterfacesProto(CKBehaviorPrototype **pproto);
int GetNetworkInterfaces(const CKBehaviorContext &behcontext);

CKObjectDeclaration *FillBehaviorGetNetworkInterfacesDecl()
{
    CKObjectDeclaration *od = CreateCKObjectDeclaration("Get Network Interfaces");
    od->SetDescription("Fills an array with information about available network interfaces.");
    od->SetCategory("Network/Embedded Server");
    od->SetType(CKDLL_BEHAVIORPROTOTYPE);
    od->SetGuid(CKGUID(0x70DB7142, 0x378F10A1));
    od->SetAuthorGuid(VIRTOOLS_GUID);
    od->SetAuthorName("Virtools");
    od->SetVersion(0x00010000);
    od->SetCreationFunction(CreateGetNetworkInterfacesProto);
    od->SetCompatibleClassId(CKCID_BEOBJECT);
    return od;
}

CKERROR CreateGetNetworkInterfacesProto(CKBehaviorPrototype **pproto)
{
    CKBehaviorPrototype *proto = CreateCKBehaviorPrototype("Get Network Interfaces");
    if (!proto)
        return CKERR_OUTOFMEMORY;
    proto->DeclareInput("In");
    proto->DeclareOutput("Out");
    proto->DeclareInParameter("Array", CKPGUID_DATAARRAY);

    proto->SetFlags(CK_BEHAVIORPROTOTYPE_NORMAL);
    proto->SetFunction(GetNetworkInterfaces);

    *pproto = proto;
    return CK_OK;
}

int GetNetworkInterfaces(const CKBehaviorContext &behcontext)
{
    CKBehavior *beh = behcontext.Behavior;

    beh->ActivateInput(0, FALSE);
    beh->ActivateOutput(0);
    CKDataArray *array = (CKDataArray *)beh->GetInputParameterObject(0);
    if (!array)
        return CKBR_OK;
    array->Clear(TRUE);
    if (array->GetColumnCount() < 4 || array->GetColumnType(0) != CKARRAYTYPE_STRING ||
        array->GetColumnType(1) != CKARRAYTYPE_STRING || array->GetColumnType(2) != CKARRAYTYPE_PARAMETER ||
        array->GetColumnType(3) != CKARRAYTYPE_PARAMETER || array->GetColumnParameterGuid(2) != CKPGUID_BOOL ||
        array->GetColumnParameterGuid(3) != CKPGUID_BOOL)
        return CKBR_OK;
    XClassArray<VNKInetInterface> list;
    VNKGetNetworkInterfaces(list);
    for (int i = 0; i < list.Size(); ++i)
    {
        array->AddRow();
        array->SetElementValue(i, 0, (void *)list[i].Address.CStr());
        array->SetElementValue(i, 1, (void *)list[i].Name.CStr());
        array->SetElementValue(i, 2, &list[i].Up);
        array->SetElementValue(i, 3, &list[i].Loopback);
    }

    return CKBR_OK;
}
