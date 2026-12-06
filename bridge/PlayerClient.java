package lab;

import arc.*;
import arc.backend.headless.HeadlessApplication;
import arc.graphics.Camera;
import arc.graphics.Color;
import arc.math.geom.Vec2;
import arc.util.*;
import arc.util.serialization.Jval;
import mindustry.*;
import mindustry.core.*;
import mindustry.entities.units.BuildPlan;
import mindustry.gen.*;
import mindustry.net.*;
import mindustry.net.Packets.*;
import mindustry.ui.fragments.LoadingFragment;
import mindustry.world.Tile;

import java.io.*;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.UUID;
import java.util.ArrayDeque;
import java.util.Base64;
import java.util.concurrent.*;
import java.util.zip.InflaterInputStream;

import static mindustry.Vars.*;

/** A normal network player. Only the broker owns its stdin; no server console is here. */
public final class PlayerClient implements ApplicationListener {
    private ClientNet client;
    private boolean loaded;
    private boolean disconnected;
    private final Vec2 velocity = new Vec2();
    private final ArrayDeque<Frame> frames = new ArrayDeque<>();
    private final ArrayDeque<String> chat = new ArrayDeque<>();
    private final WatchFeed feed = new WatchFeed();
    private final String name, host;
    private final int port;
    private byte[] worldStream;
    private long sequence;
    private record Frame(long sequence, String type, byte[] payload) {}
    // Mindustry's generated RPC classes store the exact received, decompressed body
    // in DATA before the normal handler resolves any game object references.
    private static final ClassValue<Field> packetBody = new ClassValue<>() {
        @Override protected Field computeValue(Class<?> type) {
            try {
                Field field = type.getDeclaredField("DATA");
                if (field.getType() == byte[].class && field.trySetAccessible()) return field;
            } catch (NoSuchFieldException ignored) {}
            return null;
        }
    };
    Tile destination, mining, aiming;

    private PlayerClient(String[] args) {
        name = args.length > 0 ? args[0] : "LabPlayer";
        port = args.length > 1 ? Integer.parseInt(args[1]) : 6567;
        host = args.length > 2 ? args[2] : "127.0.0.1";
    }

    public static void main(String[] args) {
        Vars.platform = new Platform() {};
        PlayerClient app = new PlayerClient(args);
        Vars.net = new Net(platform.getNet()) {
            @Override public void handleClientReceived(Packet packet) {
                app.capture(packet);
                super.handleClientReceived(packet);
            }
        };
        new HeadlessApplication(app, 1f / 60f, Log::err);
    }

    @Override public void init() {
        Core.settings.setDataDirectory(Core.files.local("profile"));
        loadLocales = false;
        headless = true;
        Core.camera = new Camera();
        Core.camera.width = 800f;
        Core.camera.height = 600f;
        Vars.loadSettings();
        Vars.init();

        // Graphical NetClient callbacks require these objects even on a headless player.
        try {
            var field = sun.misc.Unsafe.class.getDeclaredField("theUnsafe");
            field.setAccessible(true);
            var allocator = (sun.misc.Unsafe)field.get(null);
            Vars.ui = (UI)allocator.allocateInstance(UI.class);
            Vars.control = (Control)allocator.allocateInstance(Control.class);
            Vars.control.sound = (mindustry.audio.SoundControl)allocator.allocateInstance(mindustry.audio.SoundControl.class);
        } catch (ReflectiveOperationException error) {
            throw new IllegalStateException("Cannot initialize the headless player", error);
        }
        ui.loadfrag = new LoadingFragment() {
            @Override public void build(arc.scene.Group parent) {}
            @Override public void show() {}
            @Override public void show(String text) {}
            @Override public void hide() {}
            @Override public void setButton(Runnable listener) {}
            @Override public void showProgressBar() {}
            @Override public void setProgress(float progress) {}
            @Override public boolean showingProgress() { return false; }
        };

        content.createBaseContent();
        content.init();
        bases.load();
        player = Player.create();
        player.name = name;
        player.color.set(Color.valueOf("2cabfe"));
        Core.settings.put("name", player.name);

        Core.app.addListener(new ApplicationListener() {
            @Override public void update() { asyncCore.begin(); }
        });
        Core.app.addListener(logic = new Logic());
        Core.app.addListener(netServer = new NetServer());
        Core.app.addListener(netClient = client = new ClientNet());
        Core.app.addListener(new ApplicationListener() {
            @Override public void update() { asyncCore.end(); }
        });

        net.handleClient(Connect.class, event -> {
            net.setClientLoaded(false);
            player.admin = false;
            Groups.clear();
            ConnectPacket packet = new ConnectPacket();
            packet.name = player.name;
            packet.locale = "en";
            packet.mods = mods.getModStrings();
            packet.mobile = false;
            packet.versionType = mindustry.core.Version.type;
            packet.color = player.color.rgba();
            packet.usid = UUID.randomUUID().toString();
            packet.uuid = platform.getUUID();
            net.send(packet, true);
        });
        net.handleClient(WorldStream.class, stream -> {
            try {
                byte[] received = stream.stream.readAllBytes();
                NetworkIO.loadWorld(new InflaterInputStream(new ByteArrayInputStream(received)));
                worldStream = state.rules.fog ? null : received;
                state.set(GameState.State.playing);
                net.setClientLoaded(true);
                loaded = true;
                Core.app.post(Call::connectConfirm);
            } catch (Exception error) {
                Log.err(error);
                disconnected = true;
            }
        });
        net.handleClient(StreamBegin.class, packet -> {
            if (packet.type == Net.packetIdAssetStream) {
                Threads.daemon(() -> {
                    try {
                        NetworkIO.loadAssets(packet.incrementalStream);
                        Core.app.post(Call::requestWorld);
                    } catch (Exception error) {
                        Log.err(error);
                        Core.app.post(() -> disconnected = true);
                    }
                });
            }
        });
        net.handleClient(Disconnect.class, packet -> disconnected = true);
        net.handleClient(KickCallPacket.class, packet -> disconnected = true);
        net.handleClient(KickCallPacket2.class, packet -> disconnected = true);
        // Rendering these packets needs a UI; they do not change playable world state.
        net.handleClient(SendMessageCallPacket.class, packet -> {});
        net.handleClient(SendMessageCallPacket2.class, packet -> {
            if (packet.unformatted != null && packet.playersender != player) {
                if (chat.size() == 64) chat.removeFirst();
                chat.addLast(packet.unformatted);
            }
        });

        Threads.daemon(this::serve);
        feed.start();
        net.connect(host, port, () -> {});
    }

    private void serve() {
        PlayerIO io = new PlayerIO(this);
        try (var lines = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
            String line;
            while ((line = lines.readLine()) != null) {
                final String input = line;
                var result = new CompletableFuture<Jval>();
                Core.app.post(() -> {
                    try { result.complete(io.request(Jval.read(input))); }
                    catch (Exception error) { result.complete(Jval.newObject().put("error", error.toString())); }
                });
                Jval reply = result.get(8, TimeUnit.SECONDS);
                System.out.println("PLAYER " + reply.toString(Jval.Jformat.plain));
                System.out.flush();
            }
        } catch (Exception error) { Log.err(error); }
        Core.app.exit();
    }

    boolean connected() { return loaded && !disconnected && net.client() && state.isGame(); }
    boolean deadConnection() { return disconnected; }

    Jval drainChat() {
        Jval messages = Jval.newArray();
        while (!chat.isEmpty()) messages.add(chat.removeFirst());
        return messages;
    }

    private void capture(Packet packet) {
        Class<?> type = packet.getClass();
        if (!loaded || !packet.allow(false) || !type.getPackageName().equals("mindustry.gen")) return;
        Field field = packetBody.get(type);
        if (field == null) return;
        try {
            byte[] payload = (byte[])field.get(packet);
            feed.packet(packet, payload);
            // The SDK's raw packet view stays restricted to team-filtered entities under fog.
            if (state.rules.fog && !(packet instanceof EntitySnapshotCallPacket)) return;
            if (frames.size() == 96) frames.removeFirst();
            frames.addLast(new Frame(++sequence, type.getSimpleName(), payload));
        } catch (IllegalAccessException e) {
            throw new IllegalStateException("cannot read received RPC body", e);
        }
    }

    Jval worldChunk(int offset, int length) {
        if (worldStream == null || state.rules.fog) throw new IllegalStateException("world stream restricted by fog");
        if (offset < 0 || offset > worldStream.length) throw new IllegalArgumentException("invalid stream offset");
        int end = offset + Math.min(worldStream.length - offset, Math.clamp(length, 1, 48000));
        return Jval.newObject().put("offset", offset).put("next", end).put("size", worldStream.length)
            .put("base64", Base64.getEncoder().encodeToString(Arrays.copyOfRange(worldStream, offset, end)));
    }

    Jval packets(long after, int limit) {
        Jval output = Jval.newArray();
        int bytes = 0;
        for (Frame frame : frames) {
            if (frame.sequence <= after) continue;
            if (state.rules.fog && !frame.type.equals("EntitySnapshotCallPacket")) continue;
            if (output.asArray().size >= Math.clamp(limit, 1, 24) || (bytes > 0 && bytes + frame.payload.length > 90000)) break;
            output.add(Jval.newObject().put("seq", frame.sequence).put("type", frame.type)
                .put("base64", Base64.getEncoder().encodeToString(frame.payload)));
            bytes += frame.payload.length;
        }
        long oldest = frames.isEmpty() ? 0 : frames.getFirst().sequence;
        return Jval.newObject().put("oldest", oldest).put("latest", sequence).put("frames", output);
    }

    @Override public void update() {
        if (connected()) feed.update();
        if (!connected() || player.dead()) return;
        Unit u = player.unit();
        Core.camera.position.set(u.x, u.y);
        u.validatePlans();
        BuildPlan plan = u.buildPlan();
        Tile target = destination;
        float reach = 3f;
        if (plan != null) {
            u.updateBuilding(true);
            target = world.tile(plan.x, plan.y);
            reach = u.type.buildRange * 0.65f;
        } else {
            u.updateBuilding(false);
            if (mining != null) {
                target = mining;
                reach = u.type.mineRange * 0.75f;
            }
        }
        u.mineTile = mining != null && plan == null && u.validMine(mining, true) ? mining : null;
        if (target != null && !u.within(target, reach)) {
            velocity.set(target.worldx() - u.x, target.worldy() - u.y).limit(u.speed());
            u.movePref(velocity);
            u.lookAt(velocity.angle());
        } else {
            u.vel.approachDelta(Vec2.ZERO, u.speed() * u.type.accel);
        }
        player.shooting = aiming != null && u.mineTile == null && plan == null;
        if (player.shooting) {
            player.mouseX = aiming.worldx();
            player.mouseY = aiming.worldy();
            u.aim(player.mouseX, player.mouseY, true);
        }
    }

    private class ClientNet extends NetClient {
        private final Timekeeper sync = Timekeeper.ofMillis(66);
        private final Timekeeper ping = Timekeeper.ofSeconds(1);
        private int snapshot;

        @Override public boolean isConnecting() { return !loaded && !disconnected; }
        @Override public void update() {
            if (!connected()) return;
            if (sync.poll()) {
                boolean dead = player.dead();
                Unit u = dead ? null : player.unit();
                Call.clientSnapshot(snapshot++, dead ? -1 : u.id, dead,
                    dead ? player.x : u.x, dead ? player.y : u.y,
                    dead ? 0f : u.aimX(), dead ? 0f : u.aimY(), dead ? 0f : u.rotation,
                    u instanceof Mechc m ? m.baseRotation() : 0f,
                    dead ? 0f : u.vel.x, dead ? 0f : u.vel.y, dead ? null : u.mineTile,
                    player.boosting, player.shooting, false, !dead && !u.plans.isEmpty(),
                    player.selectedBlock, player.selectedRotation,
                    !dead && player.isBuilder() ? u.plans : null,
                    Core.camera.position.x, Core.camera.position.y, Core.camera.width, Core.camera.height);
            }
            if (ping.poll()) Call.ping(Time.millis());
        }
    }
}
