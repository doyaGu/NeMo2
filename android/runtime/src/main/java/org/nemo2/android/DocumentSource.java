package org.nemo2.android;

import android.content.ContentResolver;
import android.database.Cursor;
import android.net.Uri;
import android.provider.DocumentsContract;
import android.provider.DocumentsContract.Document;

import java.io.IOException;
import java.io.InputStream;

final class DocumentSource implements ProjectStore.Source {
    private final ContentResolver resolver;
    private final Uri uri;

    DocumentSource(ContentResolver resolver, Uri uri) {
        this.resolver = resolver;
        this.uri = uri;
    }

    private InputStream open(Uri document) throws IOException {
        InputStream stream = resolver.openInputStream(document);
        if (stream == null) throw new IOException("Cannot open the selected document");
        return stream;
    }

    @Override public void copy(ProjectStore.Writer writer) throws IOException {
        if (DocumentsContract.isTreeUri(uri)) {
            directory(writer, DocumentsContract.getTreeDocumentId(uri), "");
        } else {
            try (InputStream source = open(uri)) {
                ProjectStore.zip(source).copy(writer);
            }
        }
    }

    private void directory(ProjectStore.Writer writer, String id, String parent) throws IOException {
        Uri children = DocumentsContract.buildChildDocumentsUriUsingTree(uri, id);
        String[] columns = {Document.COLUMN_DOCUMENT_ID, Document.COLUMN_DISPLAY_NAME, Document.COLUMN_MIME_TYPE};
        try (Cursor cursor = resolver.query(children, columns, null, null, null)) {
            if (cursor == null) throw new IOException("Cannot list the folder");
            while (cursor.moveToNext()) {
                String child = cursor.getString(0);
                String name = cursor.getString(1);
                if (name == null || name.contains("/")) throw new IOException("Invalid filename");
                String path = parent + name;
                if (Document.MIME_TYPE_DIR.equals(cursor.getString(2))) {
                    writer.directory(path);
                    directory(writer, child, path + "/");
                } else {
                    Uri document = DocumentsContract.buildDocumentUriUsingTree(uri, child);
                    try (InputStream stream = open(document)) { writer.file(path, stream); }
                }
            }
        }
    }
}
