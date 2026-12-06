package lab;

import arc.*;
import arc.backend.headless.HeadlessApplication;
import arc.struct.StringMap;
import arc.util.*;
import mindustry.*;
import mindustry.core.*;
import mindustry.gen.*;
import mindustry.net.*;
import mindustry.net.Packets.*;

import java.io.*;
import java.nio.ByteBuffer;
import java.util.*;
import java.util.concurrent.ArrayBlockingQueue;

import static mindustry.Vars.*;

/** A protocol endpoint with only a read end of the training client's visual feed. */
public final class MirrorRelay implements ApplicationListener {
    private final Map<NetConnection, Viewer> viewers = new HashMap<>();
    private final ArrayBlockingQueue<WatchFeed.Frame> incoming = new ArrayBlockingQueue<>(256);
    private boolean ready;

    private static class Viewer {
        boolean loading;
        final List<ByteBuffer> pending = new ArrayList<>();
        int bytes;
    }

    public static void main(String[] args) {
        var relay = new MirrorRelay();
        Vars.platform = new Platform() {};
        Vars.net = new Net(platform.getNet()) {
            @Override public void handleServerReceived(NetConnection con, Packet packet) {
                relay.receive(con, packet);
            }
        };
        new HeadlessApplication(relay, 1f / 60f, Log::err);
    }

    private void receive(NetConnection con, Packet packet) {
        if (packet instanceof ConnectPacket && !con.hasBegunConnecting) {
            con.hasBegunConnecting = true;
            viewers.put(con, new Viewer());
        } else if (packet instanceof Disconnect) {
            viewers.remove(con);
        } else if (packet instanceof ConnectConfirmCallPacket) {
            var viewer = viewers.get(con);
            if (viewer != null && viewer.loading) {
                con.hasConnected = true;
                viewer.loading = false;
                for (var frame : viewer.pending) con.send(frame.duplicate(), true);
                viewer.pending.clear();
                viewer.bytes = 0;
            }
        } else if (con.hasConnected && packet instanceof PingCallPacket ping) {
            ping.handled();
            var response = new PingResponseCallPacket();
            response.time = ping.time;
            con.send(response, false);
        }
        // All game input, including movement, chat and build plans, ends here.
    }

    @Override public void init() {
        headless = true;
        loadLocales = false;
        Core.settings.setDataDirectory(Core.files.local("profile"));
        Vars.loadSettings();
        Vars.init();
        netServer = new NetServer();
        Core.settings.put("servername", "Serpulo Lab | Watch");
        state.map = new mindustry.maps.Map(StringMap.of("name", "Training broadcast"));
        try {
            net.host(6567);
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
        Threads.daemon(() -> {
            try (var in = new DataInputStream(new BufferedInputStream(System.in))) {
                while (true) {
                    int type = in.readInt(), length = in.readInt();
                    if (length < 0 || length > 64 * 1024 * 1024) throw new IOException("invalid frame size");
                    byte[] data = new byte[length];
                    in.readFully(data);
                    incoming.put(new WatchFeed.Frame(type, data));
                }
            } catch (EOFException ignored) {
            } catch (Exception e) {
                Log.err(e);
            } finally {
                Core.app.exit();
            }
        });
    }

    @Override public void update() {
        for (int n = 0; n < 256; n++) {
            var frame = incoming.poll();
            if (frame == null) break;
            if (frame.type() < 0) {
                for (var entry : viewers.entrySet()) {
                    var con = entry.getKey();
                    var viewer = entry.getValue();
                    if (frame.type() == WatchFeed.RESET && (con.hasConnected || viewer.loading)) {
                        // Rejoin after a feed gap. Do not mix two world streams on one connection.
                        con.close();
                    } else if (!con.hasConnected && !viewer.loading) {
                        var world = new WorldStream();
                        world.stream = new ByteArrayInputStream(frame.data());
                        con.sendStream(world);
                        viewer.loading = true;
                    }
                }
                if (!ready) {
                    ready = true;
                    System.out.println("MIRROR_READY");
                }
            } else {
                if (viewers.isEmpty()) continue;
                var raw = ByteBuffer.allocate(4 + frame.data().length);
                raw.put((byte)frame.type()).putShort((short)frame.data().length).put((byte)0).put(frame.data()).flip();
                for (var entry : viewers.entrySet()) {
                    var con = entry.getKey();
                    var viewer = entry.getValue();
                    if (con.hasConnected) con.send(raw.duplicate(), true);
                    else if (viewer.loading) {
                        // WorldStream chunks are asynchronous. Replay deltas only after the client's ACK.
                        if ((viewer.bytes += raw.remaining()) <= 2_000_000) viewer.pending.add(raw);
                        else con.close();
                    }
                }
            }
        }
    }
}
