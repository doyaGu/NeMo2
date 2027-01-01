package org.nemo2.plugintest;

import android.app.Activity;
import android.graphics.PixelFormat;
import android.os.Bundle;
import android.util.Log;
import android.view.SurfaceView;
import android.widget.LinearLayout;
import org.nemo2.android.NemoView;

/** Exercise the public Surface callbacks without changing device orientation. */
public final class SurfaceTest extends Activity {
    private static native boolean rejectNextAttach();
    private static native boolean resumed();
    private NemoView view, peer;
    private enum Step { START, UNAVAILABLE, DETACHED, REJECT, RESUME, CHECK, DONE }
    private volatile Step step = Step.START;
    private int inputs;

    private static void fail(String message) { throw new AssertionError(message); }

    private void loseSurface() {
        SurfaceView unavailable = new SurfaceView(this);
        view.surfaceChanged(unavailable.getHolder(), PixelFormat.OPAQUE, view.getWidth(), view.getHeight());
    }

    private void bind() {
        view.surfaceChanged(view.getHolder(), PixelFormat.OPAQUE, view.getWidth(), view.getHeight());
    }

    private void onError(String message) {
        if (step == Step.UNAVAILABLE && "Surface unavailable".equals(message)) {
            step = Step.DETACHED;
        } else if (step == Step.REJECT && "Scene attachment failed".equals(message)) {
            step = Step.RESUME;
            bind();
        } else fail(step + " · " + message);
    }

    private int poll(int mask) {
        if (step == Step.START) {
            step = Step.UNAVAILABLE;
            runOnUiThread(this::loseSurface);
        } else if (step == Step.RESUME) {
            step = Step.CHECK;
            return 1;
        } else if (step == Step.CHECK) {
            if (!resumed()) fail("Expected one rejected attach, one successful attach and one key");
            step = Step.DONE;
            Log.i("NeMo2.SurfaceTest", "Surface recovery and input isolation passed");
        }
        return 0;
    }

    private int pollPeer(int mask) {
        if (step != Step.DETACHED) return 0;
        if (++inputs <= 120) return mask ^ 1;
        if (!rejectNextAttach()) fail("Detached view received peer input");
        step = Step.REJECT;
        runOnUiThread(this::bind);
        return 0;
    }

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        System.loadLibrary("surface_test");
        view = NemoView.scene(this, "surface_test", this::onError);
        peer = NemoView.scene(this, "plugin_test", SurfaceTest::fail);
        view.setKeySource(new int[]{4}, this::poll);
        peer.setKeySource(new int[]{4}, this::pollPeer);
        LinearLayout row = new LinearLayout(this);
        row.addView(view, new LinearLayout.LayoutParams(0, -1, 1));
        row.addView(peer, new LinearLayout.LayoutParams(0, -1, 1));
        setContentView(row);
    }

    @Override protected void onResume() {
        super.onResume();
        view.setForeground(true);
        peer.setForeground(true);
    }

    @Override protected void onPause() {
        view.setForeground(false);
        peer.setForeground(false);
        super.onPause();
    }

    @Override protected void onDestroy() {
        view.close();
        peer.close();
        super.onDestroy();
    }
}
