package org.nemo2.android;

import java.util.ArrayList;
import java.util.function.Consumer;

/** One system request for all audible views. All calls use the engine thread. */
final class PlaybackFocus {
    enum Change { GRANTED, INTERRUPTED, LOST }

    interface Driver {
        boolean request(Consumer<Change> listener);
        void abandon();
    }

    private final Driver driver;
    private final ArrayList<Consumer<Boolean>> outputs = new ArrayList<>();
    private boolean granted;
    private int generation;

    PlaybackFocus(Driver driver) { this.driver = driver; }

    void start(Consumer<Boolean> output) {
        if (outputs.contains(output)) return;
        if (outputs.isEmpty()) {
            int token = ++generation;
            granted = driver.request(change -> {
                if (token != generation) return;
                granted = change == Change.GRANTED;
                for (Consumer<Boolean> client : outputs) client.accept(granted);
                // A permanent loss requires a new playback request. Ignore
                // queued notifications from this request, even a late gain.
                if (change == Change.LOST) {
                    ++generation;
                    driver.abandon();
                }
            });
        }
        outputs.add(output);
        output.accept(granted);
    }

    void stop(Consumer<Boolean> output) {
        if (!outputs.remove(output)) return;
        output.accept(false);
        if (outputs.isEmpty()) {
            ++generation;
            granted = false;
            driver.abandon();
        }
    }
}
