package lab;

import arc.util.Log;
import arc.util.Threads;
import mindustry.gen.*;
import mindustry.net.Net;
import mindustry.net.NetworkIO;
import mindustry.net.Packet;

import java.io.*;
import java.util.Set;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.zip.DeflaterOutputStream;

import static mindustry.Vars.player;

/** One writer, no command channel. Only a reader attached to the FIFO enables recording. */
final class WatchFeed {
    static final int WORLD = -1, RESET = -2;
    record Frame(int type, byte[] data) {}
    private static final Set<Class<?>> visuals = Set.of(
        EntitySnapshotCallPacket.class, StateSnapshotCallPacket.class, BlockSnapshotCallPacket.class,
        HiddenSnapshotCallPacket.class, BeginPlaceCallPacket.class, BeginBreakCallPacket.class,
        ConstructFinishCallPacket.class, DeconstructFinishCallPacket.class, BuildDestroyedCallPacket.class,
        BuildHealthUpdateCallPacket.class, TileConfigCallPacket.class, RotateBlockCallPacket.class,
        UnitSpawnCallPacket.class, UnitDeathCallPacket.class, UnitDestroyCallPacket.class,
        UnitDespawnCallPacket.class, UnitCapDeathCallPacket.class, UnitSafeDeathCallPacket.class,
        UnitEnvDeathCallPacket.class, UnitBlockSpawnCallPacket.class, PlayerSpawnCallPacket.class,
        PlayerDisconnectCallPacket.class, SetTileCallPacket.class, RemoveTileCallPacket.class,
        SetFloorCallPacket.class, SetOverlayCallPacket.class, SetTeamCallPacket.class,
        SetItemCallPacket.class, SetItemsCallPacket.class, SetLiquidCallPacket.class,
        TransferInventoryCallPacket.class, TransferItemToCallPacket.class, TransferItemToUnitCallPacket.class,
        TransferItemEffectCallPacket.class, TakeItemsCallPacket.class, DropItemCallPacket.class,
        SetLiquidsCallPacket.class, ClearItemsCallPacket.class, ClearLiquidsCallPacket.class,
        SetTileBlocksCallPacket.class, SetTileFloorsCallPacket.class, SetTileOverlaysCallPacket.class,
        SetTileItemsCallPacket.class, SetTileLiquidsCallPacket.class, FillTileBlocksCallPacket.class,
        FillTileFloorsCallPacket.class, FillTileOverlaysCallPacket.class, SetTeamsCallPacket.class,
        AutoDoorToggleCallPacket.class, UnitEnteredPayloadCallPacket.class, PayloadDroppedCallPacket.class,
        PickedBuildPayloadCallPacket.class, PickedUnitPayloadCallPacket.class, DestroyPayloadCallPacket.class,
        AssemblerDroneSpawnedCallPacket.class, AssemblerUnitSpawnedCallPacket.class,
        UnitTetherBlockSpawnedCallPacket.class, LogicExplosionCallPacket.class,
        SetRuleCallPacket.class, SetRulesCallPacket.class, SetObjectivesCallPacket.class,
        ClearObjectivesCallPacket.class, CompleteObjectiveCallPacket.class, SetFlagCallPacket.class,
        CreateMarkerCallPacket.class, RemoveMarkerCallPacket.class, UpdateMarkerCallPacket.class,
        UpdateMarkerTextCallPacket.class, UpdateMarkerTextureCallPacket.class, SpawnEffectCallPacket.class,
        CreateBulletCallPacket.class, CreateWeatherCallPacket.class, EffectCallPacket.class,
        EffectCallPacket2.class, EffectReliableCallPacket.class, GameOverCallPacket.class
    );
    private volatile ArrayBlockingQueue<Frame> sink;
    private ArrayBlockingQueue<Frame> initialized;
    private Player viewer;
    private long nextWorld;

    void start() {
        File fifo = new File("/match/client/watch.fifo");
        if (!fifo.exists()) return;
        Threads.daemon(() -> {
            while (true) {
                // Opening a FIFO or writing to a slow mirror can block only this thread.
                try (var out = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(fifo)))) {
                    var queue = new ArrayBlockingQueue<Frame>(256);
                    sink = queue;
                    while (true) {
                        Frame frame = queue.take();
                        out.writeInt(frame.type);
                        out.writeInt(frame.data.length);
                        out.write(frame.data);
                        out.flush();
                    }
                } catch (InterruptedException e) {
                    return;
                } catch (IOException e) {
                    // The window can be closed and reopened during the same match.
                } finally {
                    sink = null;
                }
            }
        });
    }

    void packet(Packet packet, byte[] data) {
        var queue = sink;
        if (queue != null && queue == initialized && visuals.contains(packet.getClass())) {
            if (!queue.offer(new Frame(Byte.toUnsignedInt(Net.getPacketId(packet)), data))) {
                queue.clear();
                initialized = null;  // A dropped delta requires a new baseline for existing viewers.
            }
        }
    }

    void update() {
        var queue = sink;
        long now = System.nanoTime();
        if (queue == null || now < nextWorld || queue.remainingCapacity() == 0) return;
        nextWorld = now + 3_000_000_000L;
        try {
            if (viewer == null) {
                viewer = Player.create();
                viewer.id(Integer.MAX_VALUE - 10);
                viewer.name = "Observer";
            }
            viewer.team(player.team());
            viewer.set(player.x, player.y);
            var bytes = new ByteArrayOutputStream();
            NetworkIO.writeWorld(viewer, new DeflaterOutputStream(bytes));
            if (queue.offer(new Frame(queue == initialized ? WORLD : RESET, bytes.toByteArray()))) {
                initialized = queue;
            }
        } catch (RuntimeException e) {
            // A recording failure must not take down the player's application thread.
            Log.err(e);
        }
    }
}
