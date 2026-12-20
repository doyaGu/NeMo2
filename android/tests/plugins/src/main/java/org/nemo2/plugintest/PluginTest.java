package org.nemo2.plugintest;

import android.app.Activity;
import android.os.Bundle;
import android.util.Log;
import android.widget.TextView;
import org.libsdl.app.SDL;

public final class PluginTest extends Activity {
    private static native String checkStartup(boolean conflict);

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        System.loadLibrary("SDL3");
        SDL.setupJNI();
        SDL.initialize();
        SDL.setContext(this);
        System.loadLibrary("plugin_test");
        for (int i = 0; i < 2; ++i) {
            String failure = checkStartup(i == 0);
            if (failure != null) throw new AssertionError(failure);
        }
        TextView report = new TextView(this);
        report.setText("Plugin conflict, rollback and retry passed. Project paths and sound lifetime passed.");
        setContentView(report);
        Log.i("NeMo2.PluginTest", report.getText().toString());
    }
}
