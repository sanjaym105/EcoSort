const fetch = require("node-fetch");
const fs = require("fs");
const path = require("path");
const FormData = require("form-data");

const Scan = require("../models/Scan");
const User = require("../models/User");
const Reward = require("../models/Reward");

const { computeHash, isSimilar } = require("../utils/pHash");

// ─────────────────────────────────────────────────────────────
// POINTS SYSTEM
// ─────────────────────────────────────────────────────────────
const POINTS_MAP = {
  Hazardous: 15,
  Recycleable: 10,
  Reusable: 8,
};

// ─────────────────────────────────────────────────────────────
// LIMITS
// ─────────────────────────────────────────────────────────────
const LIMITS = {
  MIN_INTERVAL_SEC: 10,
  MAX_PER_HOUR: 30,
  MAX_PER_DAY: 100,
  HASH_THRESHOLD: 10,
  RECENT_HASHES_N: 50,
};

const lastScanTime = new Map();

// ─────────────────────────────────────────────────────────────
// CHECK ABUSE
// ─────────────────────────────────────────────────────────────
async function checkAbuseRules(userId) {

  const now = Date.now();

  const last = lastScanTime.get(userId.toString());

  // Cooldown
  if (last) {

    const diff = (now - last) / 1000;

    if (diff < LIMITS.MIN_INTERVAL_SEC) {

      return {
        allowed: false,
        code: 429,
        reason: `Wait ${Math.ceil(LIMITS.MIN_INTERVAL_SEC - diff)} seconds before scanning again.`,
      };
    }
  }

  // Hour limit
  const oneHourAgo = new Date(now - 60 * 60 * 1000);

  const perHour = await Scan.countDocuments({
    user: userId,
    createdAt: { $gte: oneHourAgo },
  });

  if (perHour >= LIMITS.MAX_PER_HOUR) {

    return {
      allowed: false,
      code: 429,
      reason: "Hourly scan limit reached.",
    };
  }

  // Daily limit
  const midnight = new Date();
  midnight.setHours(0, 0, 0, 0);

  const perDay = await Scan.countDocuments({
    user: userId,
    createdAt: { $gte: midnight },
  });

  if (perDay >= LIMITS.MAX_PER_DAY) {

    return {
      allowed: false,
      code: 429,
      reason: "Daily scan limit reached.",
    };
  }

  return { allowed: true };
}

// ─────────────────────────────────────────────────────────────
// DUPLICATE CHECK
// ─────────────────────────────────────────────────────────────
async function checkDuplicate(userId, newHash, prediction) {

  if (!newHash) {
    return {
      isDuplicate: false,
      duplicateOf: null,
    };
  }

  const scans = await Scan.find({
    user: userId,
  })
    .sort({ createdAt: -1 })
    .limit(LIMITS.RECENT_HASHES_N)
    .select("imageHash prediction _id");

  for (const scan of scans) {

    if (
      scan.imageHash &&
      isSimilar(newHash, scan.imageHash, LIMITS.HASH_THRESHOLD) &&
      scan.prediction === prediction
    ) {

      return {
        isDuplicate: true,
        duplicateOf: scan._id,
      };
    }
  }

  return {
    isDuplicate: false,
    duplicateOf: null,
  };
}

// ─────────────────────────────────────────────────────────────
// POST /api/scans/classify
// ─────────────────────────────────────────────────────────────
exports.classify = async (req, res) => {

  try {

    if (!req.file) {

      return res.status(400).json({
        success: false,
        message: "Image file required",
      });
    }

    const userId = req.user._id;

    const imagePath = req.file.path;

    const imageUrl = `/uploads/${req.file.filename}`;

    // ─────────────────────────────────────────────────
    // Abuse Protection
    // ─────────────────────────────────────────────────
    const abuse = await checkAbuseRules(userId);

    if (!abuse.allowed) {

      if (fs.existsSync(imagePath)) {
        fs.unlinkSync(imagePath);
      }

      return res.status(abuse.code).json({
        success: false,
        message: abuse.reason,
      });
    }

    lastScanTime.set(userId.toString(), Date.now());

    // ─────────────────────────────────────────────────
    // AI SERVICE
    // ─────────────────────────────────────────────────
    let aiResult;

    try {

      const form = new FormData();

      // IMPORTANT
      // Flask expects "image"
      form.append("image", fs.createReadStream(imagePath), req.file.originalname);

      const aiRes = await fetch(
        `${process.env.AI_SERVICE_URL || "http://127.0.0.1:5000"}/predict`,
        {
          method: "POST",
          body: form,
          headers: form.getHeaders(),
        }
      );

      if (!aiRes.ok) {
        throw new Error(`AI Service Error ${aiRes.status}`);
      }

      aiResult = await aiRes.json();

    } catch (err) {

      console.error("[AI ERROR]", err.message);

      if (fs.existsSync(imagePath)) {
        fs.unlinkSync(imagePath);
      }

      return res.status(500).json({
        success: false,
        message: "AI Service unavailable",
      });
    }

    // ─────────────────────────────────────────────────
    // AI RESPONSE
    // ─────────────────────────────────────────────────
    const {
      prediction,
      confidence,
      scores,
    } = aiResult;

    // ─────────────────────────────────────────────────
    // HASH
    // ─────────────────────────────────────────────────
    let imageHash = null;

    try {

      imageHash = computeHash(imagePath);

    } catch (err) {

      console.log("Hash error:", err.message);
    }

    // ─────────────────────────────────────────────────
    // DUPLICATE CHECK
    // ─────────────────────────────────────────────────
    const dup = await checkDuplicate(
      userId,
      imageHash,
      prediction
    );

    const isDuplicate = dup.isDuplicate;

    const duplicateOf = dup.duplicateOf;

    // ─────────────────────────────────────────────────
    // POINTS
    // ─────────────────────────────────────────────────
    const pointsEarned = isDuplicate
      ? 0
      : (POINTS_MAP[prediction] || 5);

    // ─────────────────────────────────────────────────
    // SAVE SCAN
    // ─────────────────────────────────────────────────
    const scan = await Scan.create({

      user: userId,

      imageUrl,

      imageName: req.file.originalname,

      prediction,

      confidence,

      allScores: scores,

      imageHash,

      isDuplicate,

      duplicateOf,

      pointsEarned,

      note: req.body.note || "",

      location: req.body.location || "",
    });

    // ─────────────────────────────────────────────────
    // UPDATE USER
    // ─────────────────────────────────────────────────
    const user = req.user;

    user.totalScans += 1;

    if (prediction) {

      user.scanStats[prediction] =
        (user.scanStats[prediction] || 0) + 1;
    }

    if (!isDuplicate) {

      user.points += pointsEarned;

      if (typeof user.updateTier === "function") {
        user.updateTier();
      }

      await Reward.create({

        user: userId,

        type: "earn",

        points: pointsEarned,

        description: `Classified ${prediction} waste`,

        scan: scan._id,

        balanceAfter: user.points,
      });
    }

    await user.save();

    // ─────────────────────────────────────────────────
    // RESPONSE
    // ─────────────────────────────────────────────────
    return res.json({

      success: true,

      scan: {

        _id: scan._id,

        imageUrl,

        prediction,

        confidence,

        scores,

        pointsEarned,

        isDuplicate,

        createdAt: scan.createdAt,
      },

      user: {

        points: user.points,

        tier: user.tier,

        totalScans: user.totalScans,
      },

      warning: isDuplicate
        ? "Duplicate image detected. No points awarded."
        : null,
    });

  } catch (err) {

    console.error("[CLASSIFY ERROR]", err);

    return res.status(500).json({
      success: false,
      message: err.message,
    });
  }
};

// ─────────────────────────────────────────────────────────────
// GET ALL SCANS
// ─────────────────────────────────────────────────────────────
exports.getScans = async (req, res) => {

  try {

    const scans = await Scan.find({
      user: req.user._id,
    }).sort({ createdAt: -1 });

    res.json({
      success: true,
      scans,
    });

  } catch (err) {

    res.status(500).json({
      success: false,
      message: err.message,
    });
  }
};

// ─────────────────────────────────────────────────────────────
// GET RECENT SCANS
// ─────────────────────────────────────────────────────────────
exports.getRecentScans = async (req, res) => {

  try {

    const scans = await Scan.find({
      user: req.user._id,
    })
      .sort({ createdAt: -1 })
      .limit(10);

    res.json({
      success: true,
      scans,
    });

  } catch (err) {

    res.status(500).json({
      success: false,
      message: err.message,
    });
  }
};

// ─────────────────────────────────────────────────────────────
// GET LIMITS
// ─────────────────────────────────────────────────────────────
exports.getLimits = async (req, res) => {

  try {

    const userId = req.user._id;

    const now = Date.now();

    const oneHourAgo = new Date(now - 60 * 60 * 1000);

    const midnight = new Date();
    midnight.setHours(0, 0, 0, 0);

    const perHour = await Scan.countDocuments({
      user: userId,
      createdAt: { $gte: oneHourAgo },
    });

    const perDay = await Scan.countDocuments({
      user: userId,
      createdAt: { $gte: midnight },
    });

    const last = lastScanTime.get(userId.toString());

    const cooldown = last
      ? Math.max(
        0,
        Math.ceil(
          LIMITS.MIN_INTERVAL_SEC -
          (now - last) / 1000
        )
      )
      : 0;

    res.json({

      success: true,

      limits: {

        cooldownSeconds: cooldown,

        scansLastHour: perHour,

        maxPerHour: LIMITS.MAX_PER_HOUR,

        scansToday: perDay,

        maxPerDay: LIMITS.MAX_PER_DAY,
      },
    });

  } catch (err) {

    res.status(500).json({
      success: false,
      message: err.message,
    });
  }
};

// ─────────────────────────────────────────────────────────────
// GET SINGLE SCAN
// ─────────────────────────────────────────────────────────────
exports.getScan = async (req, res) => {

  try {

    const scan = await Scan.findOne({
      _id: req.params.id,
      user: req.user._id,
    });

    if (!scan) {

      return res.status(404).json({
        success: false,
        message: "Scan not found",
      });
    }

    res.json({
      success: true,
      scan,
    });

  } catch (err) {

    res.status(500).json({
      success: false,
      message: err.message,
    });
  }
};

// ─────────────────────────────────────────────────────────────
// DELETE SCAN
// ─────────────────────────────────────────────────────────────
exports.deleteScan = async (req, res) => {

  try {

    const scan = await Scan.findOneAndDelete({
      _id: req.params.id,
      user: req.user._id,
    });

    if (!scan) {

      return res.status(404).json({
        success: false,
        message: "Scan not found",
      });
    }

    const fullPath = path.join(
      __dirname,
      "../../",
      scan.imageUrl
    );

    if (fs.existsSync(fullPath)) {
      fs.unlinkSync(fullPath);
    }

    res.json({
      success: true,
      message: "Scan deleted successfully",
    });

  } catch (err) {

    res.status(500).json({
      success: false,
      message: err.message,
    });
  }
};