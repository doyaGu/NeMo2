package org.nemo2.sample;

import android.app.Activity;
import android.content.res.Configuration;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;

import org.nemo2.android.NemoView;

public final class SampleActivity extends Activity {
    private final NemoView[] views = new NemoView[2];
    private LinearLayout panels;

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        panels = new LinearLayout(this);
        panels.setFitsSystemWindows(true);
        panels.setBackgroundColor(0xff0a1321);
        orient(getResources().getConfiguration());
        NemoView.Retained[] previous = (NemoView.Retained[]) getLastNonConfigurationInstance();
        for (int i = 0; i < views.length; ++i) addPane(i, previous == null ? null : previous[i], state);
        setContentView(panels);
    }

    @Override public Object onRetainNonConfigurationInstance() {
        NemoView.Retained[] sessions = new NemoView.Retained[views.length];
        for (int i = 0; i < views.length; ++i) sessions[i] = views[i].retain();
        return sessions;
    }

    @Override protected void onSaveInstanceState(Bundle state) {
        super.onSaveInstanceState(state);
        for (int i = 0; i < views.length; ++i) {
            state.putBoolean("paused" + i, views[i].isPaused());
            state.putBoolean("hidden" + i, views[i].getVisibility() != View.VISIBLE);
        }
    }

    private void addPane(int index, NemoView.Retained previous, Bundle state) {
        LinearLayout pane = new LinearLayout(this);
        pane.setOrientation(LinearLayout.VERTICAL);
        pane.setPadding(6, 6, 6, 6);
        LinearLayout bar = new LinearLayout(this);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        TextView title = new TextView(this);
        String label = index == 0 ? "A" : "B";
        title.setText("  " + label + "   ·   Rename");
        title.setSingleLine();
        title.setTextColor(0xff9de4f1);
        title.setTextSize(16);
        bar.addView(title, new LinearLayout.LayoutParams(0, -2, 1));
        NemoView view = previous == null ? NemoView.scene(this, "nemo_example", "orbit-" + index, title::setText)
                : previous.attach(this, title::setText);
        if (state != null) {
            if (previous == null) view.setPaused(state.getBoolean("paused" + index));
            if (state.getBoolean("hidden" + index)) view.setVisibility(View.INVISIBLE);
        }
        views[index] = view;
        title.setOnClickListener(v -> {
            if (view.isPaused() || view.getVisibility() != View.VISIBLE) return;
            view.promptText("Camera name", "Orbit " + label + " 🪐", 48, name -> {
                if (name.isEmpty()) return;
                view.commitText(name);
                title.setText("  " + label + "   ·   " + name);
            });
        });
        title.setOnLongClickListener(v -> {
            view.inspect(info -> new android.app.AlertDialog.Builder(this).setTitle("View " + label)
                    .setMessage(info).setPositiveButton(android.R.string.ok, null).show());
            return true;
        });
        Button pause = new Button(this);
        pause.setAllCaps(false);
        pause.setSelected(view.isPaused());
        pause.setText(view.isPaused() ? "Resume" : "Pause");
        pause.setOnClickListener(v -> {
            v.setSelected(!v.isSelected());
            view.setPaused(v.isSelected());
            pause.setText(v.isSelected() ? "Resume" : "Pause");
        });
        bar.addView(pause);
        Button toggle = new Button(this);
        toggle.setAllCaps(false);
        toggle.setText(view.getVisibility() == View.VISIBLE ? "Detach" : "Attach");
        toggle.setOnClickListener(v -> {
            boolean visible = view.getVisibility() == View.VISIBLE;
            view.setVisibility(visible ? View.INVISIBLE : View.VISIBLE);
            toggle.setText(visible ? "Attach" : "Detach");
        });
        bar.addView(toggle);
        pane.addView(bar);
        pane.addView(view, new LinearLayout.LayoutParams(-1, 0, 1));
        panels.addView(pane, new LinearLayout.LayoutParams(-1, -1, 1));
    }

    private void orient(Configuration config) {
        panels.setOrientation(config.orientation == Configuration.ORIENTATION_PORTRAIT
                ? LinearLayout.VERTICAL : LinearLayout.HORIZONTAL);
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
