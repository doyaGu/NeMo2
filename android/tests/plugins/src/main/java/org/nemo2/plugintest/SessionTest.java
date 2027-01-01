package org.nemo2.plugintest;

import android.app.Activity;
import android.os.Bundle;
import android.util.Log;
import android.widget.LinearLayout;
import org.nemo2.android.NemoView;

/** Exercise both views on the same SDL thread, including input before nativeFrame. */
public final class SessionTest extends Activity {
    private static native int requestPrecision(int bits);
    private final NemoView[] views = new NemoView[2];
    private final int[] precision = {24, 24};
    private int previous = -1, switches;

    private static void fail(String message) { throw new AssertionError(message); }

    private int poll(int index, int bits) {
        int actual = requestPrecision(bits);
        if (actual != precision[index])
            fail("View " + index + " expected " + precision[index] + " bits, got " + actual);
        if (previous < 0) runOnUiThread(this::showSecond);
        precision[index] = bits;
        if (previous != index) {
            if (previous >= 0 && ++switches == 8)
                Log.i("NeMo2.SessionTest", "Independent 53-bit and 64-bit precision passed");
            previous = index;
        }
        return 0;
    }

    private int first(int mask) { return poll(0, 53); }
    private int second(int mask) { return poll(1, 64); }

    private void showSecond() {
        views[1].setVisibility(NemoView.VISIBLE);
    }

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        System.loadLibrary("plugin_test");
        LinearLayout row = new LinearLayout(this);
        for (int i = 0; i < views.length; ++i) {
            views[i] = NemoView.scene(this, "plugin_test", SessionTest::fail);
            views[i].setKeySource(new int[0], i == 0 ? this::first : this::second);
            row.addView(views[i], new LinearLayout.LayoutParams(0, -1, 1));
        }
        views[1].setVisibility(NemoView.INVISIBLE);
        setContentView(row);
    }

    @Override protected void onResume() {
        super.onResume();
        for (NemoView view : views) view.setForeground(true);
    }

    @Override protected void onPause() {
        for (NemoView view : views) view.setForeground(false);
        super.onPause();
    }

    @Override protected void onDestroy() {
        for (NemoView view : views) view.close();
        super.onDestroy();
    }
}
