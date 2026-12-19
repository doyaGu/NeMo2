package org.nemo2.android;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.zip.CRC32;

/** A single application-provided state blob, independent of normal project saves. */
final class CheckpointFile {
    private static final int FORMAT = 0x4e4d3201;
    private static final int MAX = 4 + 4 * 1024 * 1024;
    private final File target;

    CheckpointFile(File path) { target = path; }

    static int checksum(byte[] data) {
        CRC32 sum = new CRC32();
        sum.update(data);
        return (int)sum.getValue();
    }

    byte[] read() throws IOException {
        if (!target.isFile()) return null;
        try (DataInputStream in = new DataInputStream(new FileInputStream(target))) {
            if (in.readInt() != FORMAT) throw new IOException("Unknown checkpoint format");
            int size = in.readInt();
            int crc = in.readInt();
            if (size < 5 || size > MAX) throw new IOException("Invalid checkpoint size");
            byte[] bytes = new byte[size];
            in.readFully(bytes);
            if (in.read() != -1 || crc != checksum(bytes)) throw new IOException("Damaged checkpoint");
            return bytes;
        }
    }

    void write(byte[] snapshot) throws IOException {
        if (snapshot.length < 5 || snapshot.length > MAX) throw new IOException("Invalid checkpoint size");
        Files.createDirectories(target.getParentFile().toPath());
        File staging = new File(target.getParentFile(), target.getName() + ".tmp");
        try (FileOutputStream stream = new FileOutputStream(staging);
             DataOutputStream out = new DataOutputStream(stream)) {
            out.writeInt(FORMAT);
            out.writeInt(snapshot.length);
            out.writeInt(checksum(snapshot));
            out.write(snapshot);
            out.flush();
            stream.getFD().sync();
        }
        Files.move(staging.toPath(), target.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
    }
}
