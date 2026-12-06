package lab;

import arc.math.geom.Point2;
import arc.math.geom.Vec2;
import arc.struct.IntSeq;
import arc.util.serialization.Jval;
import mindustry.content.Blocks;
import mindustry.ctype.UnlockableContent;
import mindustry.entities.units.BuildPlan;
import mindustry.gen.*;
import mindustry.logic.LAccess;
import mindustry.logic.Senseable;
import mindustry.type.*;
import mindustry.world.*;
import mindustry.world.blocks.defense.turrets.BaseTurret;
import mindustry.world.blocks.defense.turrets.ItemTurret;
import mindustry.world.blocks.distribution.Conveyor.ConveyorBuild;
import mindustry.world.blocks.distribution.ItemBridge;
import mindustry.world.blocks.distribution.ItemBridge.ItemBridgeBuild;
import mindustry.world.blocks.payloads.UnitPayload;
import mindustry.world.blocks.power.PowerGenerator;
import mindustry.world.blocks.power.PowerNode;
import mindustry.world.blocks.production.Drill;
import mindustry.world.blocks.production.GenericCrafter;
import mindustry.world.blocks.production.GenericCrafter.GenericCrafterBuild;
import mindustry.world.blocks.units.Reconstructor;
import mindustry.world.blocks.units.UnitBlock.UnitBuild;
import mindustry.world.blocks.units.UnitFactory;
import mindustry.world.blocks.units.UnitFactory.UnitFactoryBuild;
import mindustry.world.blocks.units.Reconstructor.ReconstructorBuild;
import mindustry.world.consumers.Consume;
import mindustry.world.consumers.ConsumeItems;
import mindustry.world.consumers.ConsumeLiquid;

import static mindustry.Vars.*;
import static arc.util.serialization.Jval.newArray;
import static arc.util.serialization.Jval.newObject;

/** JSON views of the normal player's replica and ordinary player inputs. Coordinates are tiles. */
final class PlayerIO {
    private final PlayerClient client;
    PlayerIO(PlayerClient client) { this.client = client; }

    Jval request(Jval q) {
        String op = q.getString("op");
        if (op.equals("status")) {
            return newObject().put("connected", client.connected()).put("disconnected", client.deadConnection());
        }
        if (!client.connected()) throw new IllegalStateException("player not connected");
        return switch (op) {
            case "self" -> self();
            case "units" -> units(q);
            case "area" -> area(q);
            case "building" -> buildingAt(q);
            case "buildings" -> buildings(q);
            case "block" -> blockInfo(q);
            case "catalog" -> catalog();
            case "sense" -> sense(q);
            case "chat" -> client.drainChat();
            case "say" -> {
                String text = q.getString("text", "").strip();
                if (text.isEmpty() || text.startsWith("/") || text.length() > maxTextLength
                    || text.chars().anyMatch(Character::isISOControl)) {
                    throw new IllegalArgumentException("invalid public chat message");
                }
                Call.sendChatMessage(text);
                yield newObject().put("accepted", true);
            }
            case "packets" -> client.packets(q.getLong("after", 0L), q.getInt("limit", 8));
            case "world" -> client.worldChunk(q.getInt("offset", 0), q.getInt("length", 12000));
            default -> act(op, q);
        };
    }

    private Jval self() {
        Jval result = newObject().put("team", player.team().name).put("dead", player.dead())
            .put("width", world.width()).put("height", world.height()).put("wave", state.wave)
            .put("waveSeconds", state.wavetime / 60f).put("fog", state.rules.fog);
        if (!player.dead()) {
            Unit u = player.unit();
            Jval unit = unitInfo(u).put("plans", u.plans.size)
                .put("carry", u.stack.amount).put("item", u.stack.item.name)
                .put("canMineTier", u.type.mineTier).put("capacity", u.type.itemCapacity);
            if (!u.plans.isEmpty()) {
                Jval queued = newArray();
                int shown = 0;
                for (BuildPlan plan : u.plans) {
                    if (shown++ >= 8) break;
                    Jval item = newObject().put("x", plan.x).put("y", plan.y).put("breaking", plan.breaking);
                    if (plan.block != null) item.put("block", plan.block.name).put("rot", plan.rotation);
                    queued.add(item);
                }
                unit.put("buildPlans", queued);
            }
            result.put("unit", unit);
        }
        var core = player.bestCore();
        if (core != null) result.put("core", buildingInfo(core));
        return result;
    }

    private boolean visible(Tile t) {
        if (t == null) return false;
        return !state.rules.fog || (t.build != null && t.build.team == player.team())
            || (fogControl != null && fogControl.isVisibleTile(player.team(), t.x, t.y));
    }

    private boolean visible(Unit u) {
        return u.team == player.team() || !state.rules.fog || (fogControl != null && !u.inFogTo(player.team()));
    }

    private Jval unitInfo(Unit u) {
        return newObject().put("id", u.id).put("type", u.type.name).put("team", u.team.name)
            .put("x", u.tileX()).put("y", u.tileY()).put("hp", u.health).put("maxHp", u.maxHealth)
            .put("shooting", u.isShooting).put("commandable", u.isCommandable())
            .put("vx", u.vel.x).put("vy", u.vel.y);
    }

    private static boolean page(int index, Jval q) {
        int offset = Math.max(0, q.getInt("offset", 0));
        int limit = Math.max(1, Math.min(256, q.getInt("limit", 64)));
        return index >= offset && (long)index < (long)offset + limit;
    }

    private Jval units(Jval q) {
        Jval rows = newArray();
        int total = 0;
        for (Unit u : Groups.unit) {
            if (!visible(u) || (q.has("id") && q.getInt("id", -1) != u.id)) continue;
            if (q.has("team") && !u.team.name.equals(q.getString("team"))) continue;
            if (page(total++, q)) rows.add(unitInfo(u));
        }
        return newObject().put("rows", rows).put("total", total);
    }

    private Jval area(Jval q) {
        Tile center = tile(q);
        int radius = Math.max(0, Math.min(12, q.getInt("radius", 5)));
        Jval cells = newArray();
        for (int y = Math.max(0, center.y-radius); y <= Math.min(world.height()-1, center.y+radius); y++) {
            for (int x = Math.max(0, center.x-radius); x <= Math.min(world.width()-1, center.x+radius); x++) {
                Tile t = world.tile(x, y);
                if (!visible(t)) continue;
                Jval cell = newObject().put("x", x).put("y", y).put("floor", t.floor().name)
                    .put("overlay", t.overlay().name).put("block", t.block().name).put("solid", t.solid());
                Item ore = t.drop();
                if (ore != null) cell.put("ore", ore.name);
                if (t.build != null) cell.put("anchorX", t.build.tileX()).put("anchorY", t.build.tileY())
                    .put("rot", t.build.rotation).put("team", t.build.team.name);
                cells.add(cell);
            }
        }
        return newObject().put("tiles", cells);
    }

    private Jval buildingAt(Jval q) {
        Tile t = tile(q);
        return visible(t) && t.build != null ? buildingInfo(t.build) : Jval.NULL;
    }

    private Jval buildings(Jval q) {
        String kind = q.getString("block", ""), team = q.getString("team", "");
        Jval rows = newArray();
        int total = 0;
        for (Building b : Groups.build) {
            if (!visible(b.tile) || (!kind.isEmpty() && !kind.equals(b.block.name))
                || (!team.isEmpty() && !team.equals(b.team.name))) continue;
            if (page(total++, q)) rows.add(buildingInfo(b));
        }
        return newObject().put("rows", rows).put("total", total);
    }

    private Jval buildingInfo(Building b) {
        Jval out = newObject().put("x", b.tileX()).put("y", b.tileY()).put("block", b.block.name)
            .put("size", b.block.size).put("sizeOffset", b.block.sizeOffset).put("team", b.team.name).put("rot", b.rotation)
            .put("hp", b.health).put("maxHp", b.maxHealth);
        if (b.team != player.team()) return out;
        if (b.items != null) {
            Jval items = newObject();
            b.items.each((item, amount) -> items.put(item.name, amount));
            out.put("items", items);
        }
        if (b.liquids != null && b.liquids.currentAmount() > 0.001f) {
            Jval liquids = newObject();
            b.liquids.each((liquid, amount) -> {
                if (amount > 0.001f) liquids.put(liquid.name, Math.round(amount * 100f) / 100f);
            });
            if (liquids.asObject().size > 0) out.put("liquids", liquids);
        }
        if (b.power != null) {
            out.put("power", b.power.status);
            if (b.power.graph != null) {
                var graph = b.power.graph;
                out.put("powerBalance", Math.round(graph.getPowerBalance() * 60f * 10f) / 10f)
                    .put("powerProduced", Math.round(graph.getLastPowerProduced() * 60f * 10f) / 10f)
                    .put("powerNeeded", Math.round(graph.getLastPowerNeeded() * 60f * 10f) / 10f);
                if (graph.getTotalBatteryCapacity() > 0f) {
                    out.put("battery", Math.round(graph.getBatteryStored()));
                    out.put("batteryCapacity", Math.round(graph.getTotalBatteryCapacity()));
                }
            }
        }
        Object cfg = b.config();
        if (cfg instanceof UnlockableContent c) out.put("config", c.name);
        else if (cfg instanceof Integer n) out.put("config", n);
        if (b instanceof GenericCrafterBuild c) out.put("progress", c.progress());
        if (b instanceof UnitFactoryBuild f) {
            out.put("progress", f.fraction());
            if (f.unit() != null) out.put("producing", f.unit().name);
        }
        if (b instanceof ReconstructorBuild r) out.put("progress", r.fraction());
        if (b instanceof UnitBuild prod) {
            UnitPayload payload = prod.payload;
            out.put("payload", payload == null ? Jval.NULL : Jval.valueOf(payload.unit.type.name));
            Building front = b.front();
            if (front != null && visible(front.tile)) {
                out.put("front", newObject().put("block", front.block.name).put("x", front.tileX())
                    .put("y", front.tileY()).put("solid", front.tile.solid())
                    .put("acceptsPayload", front.block.acceptsPayload).put("outputsPayload", front.block.outputsPayload));
            }
        }
        if (b instanceof ConveyorBuild belt) {
            Jval carried = newArray();
            for (int i = 0; i < belt.len; i++) {
                if (belt.ids[i] != null) carried.add(newObject().put("item", belt.ids[i].name).put("position", belt.ys[i]));
            }
            out.put("carried", carried);
        }
        if (b instanceof ItemBridgeBuild bridge && bridge.link != -1) {
            Tile other = world.tile(bridge.link);
            if (visible(other)) out.put("linkX", other.x).put("linkY", other.y);
        }
        return out;
    }

    private Jval blockInfo(Jval q) {
        Block block = content.block(q.getString("name"));
        if (block == null) throw new IllegalArgumentException("unknown block");
        Jval costs = newObject();
        for (ItemStack stack : block.requirements) costs.put(stack.item.name, stack.amount);
        Jval result = newObject().put("name", block.name).put("size", block.size).put("sizeOffset", block.sizeOffset)
            .put("category", block.category.name()).put("cost", costs)
            .put("itemCapacity", block.itemCapacity).put("solid", block.solid).put("rotate", block.rotate)
            .put("hasPower", block.hasPower).put("hasItems", block.hasItems).put("hasLiquids", block.hasLiquids)
            .put("acceptsPayload", block.acceptsPayload).put("outputsPayload", block.outputsPayload)
            .put("placeable", block.isPlaceable()).put("banned", block.isBanned());
        if (block.consPower != null) {
            if (block.consPower.usage > 0f) result.put("consumePower", Math.round(block.consPower.usage * 60f * 10f) / 10f);
            if (block.consPower.capacity > 0f) result.put("powerCapacity", Math.round(block.consPower.capacity));
        }
        if (block instanceof PowerGenerator gen) {
            result.put("powerProduction", Math.round(gen.powerProduction * 60f * 10f) / 10f);
        }
        Jval consumeItems = newObject();
        Jval consumeLiquids = newObject();
        for (Consume c : block.consumers) {
            if (c instanceof ConsumeItems ci) {
                for (ItemStack stack : ci.items) consumeItems.put(stack.item.name, stack.amount);
            } else if (c instanceof ConsumeLiquid cl) {
                consumeLiquids.put(cl.liquid.name, Math.round(cl.amount * 60f * 100f) / 100f);
            }
        }
        if (consumeItems.asObject().size > 0) result.put("consumeItems", consumeItems);
        if (consumeLiquids.asObject().size > 0) result.put("consumeLiquids", consumeLiquids);
        if (block instanceof GenericCrafter crafter) {
            result.put("craftTime", crafter.craftTime);
            Jval outputs = newObject();
            if (crafter.outputItem != null) outputs.put(crafter.outputItem.item.name, crafter.outputItem.amount);
            if (crafter.outputItems != null) {
                for (ItemStack stack : crafter.outputItems) outputs.put(stack.item.name, stack.amount);
            }
            if (outputs.asObject().size > 0) result.put("outputItems", outputs);
            if (crafter.outputLiquid != null) {
                result.put("outputLiquid", newObject().put("liquid", crafter.outputLiquid.liquid.name)
                    .put("amount", Math.round(crafter.outputLiquid.amount * 60f * 100f) / 100f));
            }
        }
        if (block instanceof Drill drill) {
            result.put("drillTier", drill.tier).put("drillTime", drill.drillTime);
        }
        if (block instanceof PowerNode node) {
            result.put("laserRange", node.laserRange).put("maxNodes", node.maxNodes);
        }
        if (block instanceof ItemBridge bridge) {
            result.put("bridgeRange", bridge.range);
        }
        if (block instanceof BaseTurret turret) {
            result.put("range", Math.round(turret.range / tilesize * 10f) / 10f);
        }
        if (block instanceof ItemTurret itemTurret) {
            Jval ammo = newArray();
            for (Item item : itemTurret.ammoTypes.keys()) ammo.add(item.name);
            result.put("ammoItems", ammo);
        }
        if (block instanceof UnitFactory factory) {
            Jval plans = newArray();
            for (var plan : factory.plans) {
                Jval items = newObject();
                for (var stack : plan.requirements) items.put(stack.item.name, stack.amount);
                plans.add(newObject().put("type", plan.unit.name).put("items", items).put("ticks", plan.time));
            }
            result.put("plans", plans);
        }
        if (block instanceof Reconstructor rec) {
            result.put("constructTime", rec.constructTime);
            Jval upgrades = newArray();
            for (UnitType[] pair : rec.upgrades) {
                if (pair.length >= 2) upgrades.add(newObject().put("from", pair[0].name).put("to", pair[1].name));
            }
            result.put("upgrades", upgrades);
        }
        return result;
    }

    private Jval catalog() {
        Jval blocks = newArray(), items = newArray(), units = newArray(), sensors = newArray();
        for (Block b : content.blocks()) if (b.placeablePlayer && b.isPlaceable() && !b.isBanned()) blocks.add(b.name);
        for (Item item : content.items()) items.add(item.name);
        for (UnitType u : content.units()) if (!u.isBanned()) units.add(u.name);
        for (LAccess sensor : LAccess.senseable) sensors.add(sensor.name());
        return newObject().put("blocks", blocks).put("items", items).put("units", units).put("sensors", sensors);
    }

    private Jval sense(Jval q) {
        Senseable target;
        if (q.has("id")) {
            Unit u = Groups.unit.getByID(q.getInt("id", -1));
            if (u == null || u.team != player.team()) return Jval.NULL;
            target = u;
        } else {
            Building b = tile(q).build;
            if (b == null || b.team != player.team()) return Jval.NULL;
            target = b;
        }
        Jval fields = newObject();
        if (q.get("fields").asArray().size > LAccess.senseable.length)
            throw new IllegalArgumentException("too many sensor names");
        for (Jval field : q.get("fields").asArray()) {
            LAccess key = LAccess.valueOf(field.asString());
            if (!java.util.Arrays.asList(LAccess.senseable).contains(key))
                throw new IllegalArgumentException("not an ordinary read-only sensor");
            Object value = target.senseObject(key);
            Jval result = Jval.NULL;
            if (value == Senseable.noSensed) {
                double n = target.sense(key);
                if (Double.isFinite(n)) result = Jval.valueOf(n);
            } else if (value instanceof UnlockableContent c) result = Jval.valueOf(c.name);
            else if (value instanceof Number n && Double.isFinite(n.doubleValue())) result = Jval.valueOf(n.doubleValue());
            else if (value instanceof String s) result = Jval.valueOf(s);
            else if (value instanceof Boolean b) result = Jval.valueOf(b);
            fields.put(key.name(), result);
        }
        return fields;
    }

    private Tile tile(Jval q) {
        Tile t = world.tile(q.getInt("x", -1), q.getInt("y", -1));
        if (t == null) throw new IllegalArgumentException("coordinate outside map");
        return t;
    }

    private Object config(Building b, Jval value) {
        if (value == null || value.isNull()) return null;
        if (value.isObject() && value.has("x") && value.has("y")) {
            Tile target = tile(value);
            if (!visible(target)) throw new IllegalArgumentException("config target outside visibility");
            return Point2.pack(target.x, target.y);
        }
        if (value.isNumber()) return value.asInt();
        String name = value.asString();
        if (b.block instanceof UnitFactory f) {
            int idx = f.plans.indexOf(p -> p.unit.name.equals(name));
            if (idx >= 0) return idx;
        }
        Item item = content.item(name);
        if (item != null) return item;
        Liquid liquid = content.liquid(name);
        if (liquid != null) return liquid;
        throw new IllegalArgumentException("unknown configuration");
    }

    private Jval act(String op, Jval q) {
        if (player.dead()) throw new IllegalStateException("respawning");
        Unit u = player.unit();
        if (op.equals("stop")) {
            client.mining = client.aiming = client.destination = null;
            u.mineTile = null;
            u.clearBuilding();
            return newObject().put("accepted", true);
        }
        Tile t = tile(q);
        if (!visible(t) && !op.equals("move") && !op.equals("command")) {
            throw new IllegalArgumentException("outside visibility");
        }
        Building b = visible(t) ? t.build : null;
        switch (op) {
            case "move" -> { client.mining = null; client.destination = t; }
            case "mine" -> {
                if (!u.validMine(t, false)) throw new IllegalArgumentException("tile cannot be mined by this unit");
                client.destination = null;
                client.mining = t;
            }
            case "aim" -> client.aiming = q.getBool("shoot", true) ? t : null;
            case "canBuild", "build" -> {
                Block block = content.block(q.getString("block"));
                int rot = Math.floorMod(q.getInt("rot", 0), 4);
                boolean valid = block != null && block.placeablePlayer && block.isPlaceable() && !block.isBanned()
                    && Build.validPlace(block, player.team(), t.x, t.y, rot);
                if (op.equals("canBuild")) return newObject().put("valid", valid);
                if (!valid) throw new IllegalArgumentException("invalid placement");
                if (u.plans.size >= 128) throw new IllegalStateException("build queue full");
                client.mining = client.destination = null;
                u.addBuild(new BuildPlan(t.x, t.y, rot, block));
            }
            case "break" -> {
                if (b == null || b.team != player.team() || !Build.validBreak(player.team(), t.x, t.y))
                    throw new IllegalArgumentException("no deconstructible friendly building");
                if (u.plans.size >= 128) throw new IllegalStateException("build queue full");
                client.mining = client.destination = null;
                u.addBuild(new BuildPlan(t.x, t.y));
            }
            case "config", "withdraw", "deposit", "rotate" -> {
                if (b == null || b.team != player.team()) throw new IllegalArgumentException("no friendly building");
                switch (op) {
                    case "config" -> Call.tileConfig(player, b, config(b, q.get("value")));
                    case "rotate" -> Call.rotateBlock(player, b, q.getBool("clockwise", true));
                    case "deposit", "withdraw" -> {
                        if (!u.within(b, itemTransferRange)) throw new IllegalArgumentException("outside transfer range");
                        if (op.equals("deposit")) Call.transferInventory(player, b);
                        else {
                            Item item = content.item(q.getString("item"));
                            if (item == null) throw new IllegalArgumentException("unknown item");
                            Call.requestItem(player, b, item, Math.max(1, Math.min(u.type.itemCapacity, q.getInt("amount", 1))));
                        }
                    }
                }
            }
            case "command" -> {
                IntSeq ids = new IntSeq();
                for (Jval id : q.get("ids").asArray()) {
                    Unit own = Groups.unit.getByID(id.asInt());
                    if (own != null && own.team == player.team() && own.isCommandable() && own != u) ids.addUnique(own.id);
                    if (ids.size >= 200) break;
                }
                if (ids.isEmpty()) throw new IllegalArgumentException("no commandable units selected");
                Unit targetUnit = null;
                if (q.has("targetUnit")) {
                    Unit cand = Groups.unit.getByID(q.getInt("targetUnit", -1));
                    if (cand != null && cand.team != player.team() && visible(cand)) targetUnit = cand;
                }
                Building targetBuild = q.getBool("attack", false) && b != null && b.team != player.team() ? b : null;
                Call.commandUnits(player, ids.toArray(), targetBuild, targetUnit,
                    new Vec2(t.worldx(), t.worldy()), q.getBool("queue", false), true);
                return newObject().put("commanded", ids.size);
            }
            default -> throw new IllegalArgumentException("unknown operation");
        }
        return newObject().put("accepted", true);
    }
}
