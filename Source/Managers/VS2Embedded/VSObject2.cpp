#include "VSServer2.h"

void VSServer2::SetOwner(VSSession2 &session, uint16_t id, uint16_t owner)
{
    session.Objects[id].Owner = owner;
    VNKMessageWriter w;
    w.Word(id);
    w.Word(owner);
    Broadcast(session, 1610, w);
}

void VSServer2::SendObject(VSClient2 &client, uint16_t id, const VSObject2 &object)
{
    VNKMessageWriter w;
    w.Word(object.Type);
    w.Word(object.Owner);
    w.Word(id);
    w.String(object.Name.CStr());
    w.Append(object.Time);
    for (int i = 0; i < object.Fields.Size(); ++i)
        w.Append(object.Fields[i]);
    client.Send(1605, w);
}

static VNKByteArray ReadField(VNKMessageReader &r, uint8_t size)
{
    if (size == 255)
    {
        VNKMessageWriter w;
        w.Block(r.Block());
        return w.data;
    }
    if (size)
        return r.Read(size);
    VNKMessageWriter w;
    w.String(r.String());
    return w.data;
}

void VSServer2::ReceiveObject(VSClient2 &client, VSSession2 &session, uint16_t code, VNKMessageReader &r)
{
    VNKMessageWriter w;
    if (code == 1603)
    {
        uint16_t type = r.Word(), ticket = r.Word();
        if (!type || type > session.Classes.Size() || session.Objects.Size() >= 4096)
            return client.Error(1310, ticket);
        VSObject2 obj;
        obj.Type = type;
        obj.Owner = client.ID;
        obj.Name = r.String();
        obj.Time = r.Read(session.LongSession ? 8 : 4);
        const VNKByteArray &sizes = session.Classes[type - 1].Sizes;
        for (int i = 0; i < sizes.Size(); ++i)
            obj.Fields.PushBack(ReadField(r, sizes[i]));
        uint16_t id = NextID(m_SessionSeed);
        while (!id || session.Objects.IsHere(id))
            ++id;
        session.Objects.Insert(id, obj);
        w.Word(type);
        w.Word(ticket);
        w.Word(id);
        client.Send(1604, w);
        for (int i = 0; i < session.Members.Size(); ++i)
            if (session.Members[i] != client.ID)
                SendObject(*m_Clients[session.Members[i]], id, obj);
        return;
    }
    if (code == 1607)
    {
        VNKByteArray time = r.Read(session.LongSession ? 8 : 4);
        while (r.Remaining())
        {
            size_t start = r.pos;
            uint16_t id = r.Word();
            if (!session.Objects.IsHere(id))
                return;
            VSObject2 &obj = session.Objects[id];
            if (obj.Owner != client.ID)
                return;
            uint32_t mask = r.Dword();
            const VNKByteArray &sizes = session.Classes[obj.Type - 1].Sizes;
            for (int i = 0; i < sizes.Size(); ++i)
                if (mask & (1u << i))
                    obj.Fields[i] = ReadField(r, sizes[i]);
            obj.Time = time;
            VNKMessageWriter update;
            update.Append(time);
            update.Write(r.data.Begin() + start, r.pos - start);
            Broadcast(session, 1607, update, client.ID);
        }
        return;
    }
    uint16_t id = r.Word();
    if (!session.Objects.IsHere(id))
        return;
    VSObject2 &obj = session.Objects[id];
    if (code == 1609)
    {
        if (!obj.Owner || obj.Owner == client.ID)
            SetOwner(session, id, client.ID);
        else
        {
            w.Word(id);
            w.Word(obj.Owner);
            client.Send(1610, w);
        }
        return;
    }
    if (obj.Owner != client.ID)
        return;
    if (code == 1608)
        SetOwner(session, id, 0);
    if (code == 1606)
    {
        w.Word(id);
        Broadcast(session, 1606, w);
        session.Objects.Remove(id);
    }
}
