using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using UnityEngine.Networking;
using GaussianSplatting.Runtime;

/// <summary>
/// Localized (spatial) sound for photo memories.
///
/// For the memory currently shown by the GaussianSplatRenderer this loads
/// StreamingAssets/SoundMaps/&lt;memory&gt;.sounds.json (made by
/// Tools/LocalizedSound/sound_map_builder.py: things in the photo that make
/// sound - sea, river, birds, people, town - lifted into 3D) and builds a
/// soundscape from two layers per source:
///
///  * Beds  - long seamless loops (60-90 s, several variants) playing from
///            the source's emitter points.
///  * Shots - short distinct details (a blackbird phrase, a gull, a wave on
///            the rocks, someone laughing, a scooter passing...) fired at
///            random times from random points around the source, with random
///            pitch/volume and no immediate repeats, so it never loops audibly.
///
/// Clips live in Resources/LocalizedSounds/&lt;label&gt;/{beds,shots}[_&lt;flavor&gt;]/.
/// All sounds are 3D: louder when you walk towards them, quieter and muffled
/// when you move away. They follow the splat transform, fade with the memory's
/// materialisation / distance forgetting and swap when the memory changes.
/// </summary>
[DisallowMultipleComponent]
public class LocalizedSoundController : MonoBehaviour
{
    [Serializable]
    public class CategoryOverride
    {
        [Tooltip("Category label used in the sound maps, e.g. sea_waves, birds, people_chatter.")]
        public string label;
        [Tooltip("Replace the background loops (leave empty to keep the built-in ones).")]
        public AudioClip[] beds;
        [Tooltip("Replace the one-off detail sounds (leave empty to keep the built-in ones).")]
        public AudioClip[] shots;
        [Range(0f, 2f)] public float bedVolume = 1f;
        [Range(0f, 2f)] public float shotVolume = 1f;
        [Tooltip("Average seconds between detail sounds. 0 = category default.")]
        public float shotInterval = 0f;
    }

    [Header("References (auto-found on this GameObject)")]
    [SerializeField] private GaussianSplatRenderer splat;
    [SerializeField] private MemoryOpacityController opacityController;

    [Header("Sound Library")]
    [Tooltip("Optional per-category replacements, e.g. real field recordings.")]
    [SerializeField] private List<CategoryOverride> overrides = new();
    [SerializeField] private string resourcesFolder = "LocalizedSounds";
    [SerializeField] private string soundMapFolder = "SoundMaps";

    [Header("Mix")]
    [SerializeField, Range(0f, 1f)] private float masterVolume = 0.9f;
    [SerializeField, Range(0f, 2f)] private float bedLevel = 1f;
    [SerializeField, Range(0f, 2f)] private float detailLevel = 1f;
    [Tooltip("More or fewer detail sounds (birdsong phrases, voices, gulls...). 1 = default.")]
    [SerializeField, Range(0f, 3f)] private float detailDensity = 1f;
    [SerializeField] private float fadeSpeed = 2.5f;

    [Header("3D Distance Behaviour")]
    [SerializeField] private float pointMinDistance = 0.8f;
    [SerializeField] private float regionMinDistance = 1.5f;
    [SerializeField] private float maxDistance = 30f;
    [SerializeField, Range(0f, 360f)] private float regionSpread = 90f;

    [Header("Air Absorption (muffled when far)")]
    [SerializeField] private bool distanceLowPass = true;
    [SerializeField] private float nearCutoff = 22000f;
    [SerializeField] private float farCutoff = 3500f;
    [SerializeField] private float farCutoffDistance = 10f;

    [Header("Debug")]
    [SerializeField] private bool drawGizmos = true;
    [SerializeField] private bool logLoading = true;

    // Category defaults: average seconds between details, bed and detail level.
    private static readonly Dictionary<string, (float interval, float bed, float shot)> Defaults = new()
    {
        { "water_stream",   (5f,  1.0f, 0.8f) },
        { "sea_waves",      (6f,  1.0f, 0.8f) },
        { "birds",          (2.5f,0.8f, 0.9f) },
        { "bird",           (5f,  0.0f, 1.0f) },
        { "wind",           (7f,  1.0f, 0.7f) },
        { "cicadas",        (8f,  1.0f, 0.8f) },
        { "people_chatter", (2.2f,0.9f, 0.9f) },
        { "footsteps",      (6f,  0.0f, 0.8f) },
        { "city_ambience",  (6f,  1.0f, 0.8f) },
        { "traffic",        (5f,  1.0f, 0.9f) },
        { "monkey",         (4f,  0.0f, 1.0f) },
        { "dog",            (8f,  0.0f, 1.0f) },
        { "plastic_rustle", (6f,  0.0f, 0.8f) },
        { "lamp_hum",       (12f, 1.0f, 0.6f) },
        { "power_hum",      (9f,  1.0f, 0.7f) },
        { "fire",             (2f,   1.0f, 0.8f) },
        { "room",             (20f,  1.0f, 0.5f) },
        { "rain",             (4.5f, 1.0f, 0.7f) },
        { "thunder",          (9.0f, 0.0f, 0.9f) },
        { "waterfall",        (5.0f, 1.0f, 0.8f) },
        { "lake_lapping",     (5.5f, 1.0f, 0.7f) },
        { "fountain",         (4.5f, 1.0f, 0.75f) },
        { "leaves_rustle",    (6.0f, 1.0f, 0.75f) },
        { "crickets_night",   (5.0f, 1.0f, 0.8f) },
        { "cafe_restaurant",  (3.2f, 0.9f, 0.85f) },
        { "market_crowd",     (3.0f, 0.9f, 0.85f) },
        { "children_playing", (3.5f, 0.8f, 0.9f) },
        { "church_bells",     (12f,  0.6f, 0.9f) },
        { "train",            (10f,  0.8f, 0.9f) },
        { "harbor_boats",     (6.0f, 1.0f, 0.85f) },
        { "cat",              (6.0f, 0.0f, 1.0f) },
        { "kitchen_clock",    (8.0f, 0.8f, 0.7f) },
    };

    private class Clips { public AudioClip[] beds; public AudioClip[] shots; public float bedVol = 1f, shotVol = 1f, interval; }

    private class Voice
    {
        public AudioSource source;
        public AudioLowPassFilter lowPass;
        public float baseVolume;
    }

    private class ActiveSource
    {
        public SoundSource data;
        public Clips clips;
        public Vector3[] localPoints;
        public float spreadRadius;
        public readonly List<Voice> beds = new();
        public readonly List<Voice> shotPool = new();
        public int nextShotVoice;
        public float nextShotTime;
        public readonly Queue<int> recent = new();
    }

    private readonly List<ActiveSource> active = new();
    private readonly Dictionary<string, Clips> clipCache = new();
    private Transform container;
    private string loadedMemory, pendingMemory;
    private Coroutine loadRoutine;
    private float currentWeight, switchFade = 1f;
    private Transform listener;
    private bool muted;
    private float muteFade = 1f;

    private const string PrefMaster = "LocalizedSound.MasterVolume";
    private const string PrefMuted = "LocalizedSound.Muted";
    private const string PrefDensity = "LocalizedSound.DetailDensity";
    private const string PrefBed = "LocalizedSound.BedLevel";

    // ------------------------------------------------------------- public settings (palm menu)

    /// <summary>Overall volume of the localized memory sounds (0..1).</summary>
    public float MasterVolume
    {
        get => masterVolume;
        set { masterVolume = Mathf.Clamp01(value); PlayerPrefs.SetFloat(PrefMaster, masterVolume); }
    }

    /// <summary>Silences all localized memory sounds (smoothly faded).</summary>
    public bool Muted
    {
        get => muted;
        set { muted = value; PlayerPrefs.SetInt(PrefMuted, muted ? 1 : 0); }
    }

    /// <summary>How often one-off details (birdsong, voices, gulls...) happen. 1 = default.</summary>
    public float DetailDensity
    {
        get => detailDensity;
        set { detailDensity = Mathf.Clamp(value, 0f, 3f); PlayerPrefs.SetFloat(PrefDensity, detailDensity); }
    }

    /// <summary>Level of the continuous background ambience loops. 1 = default.</summary>
    public float BedLevel
    {
        get => bedLevel;
        set { bedLevel = Mathf.Clamp(value, 0f, 2f); PlayerPrefs.SetFloat(PrefBed, bedLevel); }
    }

    // ---------------------------------------------------------------------

    private void Awake()
    {
        if (splat == null) splat = GetComponent<GaussianSplatRenderer>();
        if (opacityController == null) opacityController = GetComponent<MemoryOpacityController>();
        container = new GameObject("LocalizedSounds").transform;
        container.SetParent(transform, false);

        masterVolume = Mathf.Clamp01(PlayerPrefs.GetFloat(PrefMaster, masterVolume));
        muted = PlayerPrefs.GetInt(PrefMuted, 0) == 1;
        muteFade = muted ? 0f : 1f;
        detailDensity = Mathf.Clamp(PlayerPrefs.GetFloat(PrefDensity, detailDensity), 0f, 3f);
        bedLevel = Mathf.Clamp(PlayerPrefs.GetFloat(PrefBed, bedLevel), 0f, 2f);
    }

    private void OnDisable() { foreach (var v in AllVoices()) if (v.source != null) v.source.Pause(); }
    private void OnEnable()  { foreach (var v in AllVoices()) if (v.source != null && v.source.clip != null) v.source.UnPause(); }

    private IEnumerable<Voice> AllVoices()
    {
        foreach (var a in active) { foreach (var v in a.beds) yield return v; foreach (var v in a.shotPool) yield return v; }
    }

    private void Update()
    {
        if (splat == null) return;

        // Follow whatever memory the renderer shows (scene default, palm menu,
        // photo recognition...). Wait until the splat has loaded.
        string memory = MemoryKey(splat.m_SourcePath);
        if (splat.enabled && memory != loadedMemory && memory != pendingMemory && !splat.isLoading)
        {
            pendingMemory = memory;
            if (loadRoutine != null) StopCoroutine(loadRoutine);
            loadRoutine = StartCoroutine(SwitchTo(memory));
        }

        float target = !splat.enabled
            ? 0f
            : (opacityController != null ? Mathf.Clamp01(opacityController.EffectiveVisibility) : 1f);
        currentWeight = Mathf.Lerp(currentWeight, target, 1f - Mathf.Exp(-fadeSpeed * Time.deltaTime));
        muteFade = Mathf.MoveTowards(muteFade, muted ? 0f : 1f, Time.deltaTime * 4f);
        float w = currentWeight * switchFade * muteFade;

        if (listener == null)
        {
            var l = FindAnyObjectByType<AudioListener>();
            if (l != null) listener = l.transform;
        }

        foreach (var a in active)
        {
            foreach (var v in a.beds)
            {
                v.source.volume = masterVolume * bedLevel * v.baseVolume * w;
                if (w > 0.01f && !v.source.isPlaying) v.source.Play();
                else if (w <= 0.005f && v.source.isPlaying) v.source.Pause();
                UpdateLowPass(v);
            }
            foreach (var v in a.shotPool)
            {
                if (v.source.isPlaying) v.source.volume = masterVolume * detailLevel * v.baseVolume * w;
                UpdateLowPass(v);
            }
            if (w > 0.05f && detailDensity > 0.01f && a.clips.shots.Length > 0 && Time.time >= a.nextShotTime)
            {
                FireShot(a, w);
                ScheduleNext(a);
            }
        }
    }

    private void UpdateLowPass(Voice v)
    {
        if (!distanceLowPass || v.lowPass == null || listener == null) return;
        float d = Vector3.Distance(listener.position, v.source.transform.position);
        float t = Mathf.Clamp01(d / Mathf.Max(0.01f, farCutoffDistance));
        v.lowPass.cutoffFrequency = nearCutoff * Mathf.Pow(farCutoff / nearCutoff, t);
    }

    // ------------------------------------------------------------- details

    private void ScheduleNext(ActiveSource a)
    {
        float mean = Mathf.Max(0.2f, a.clips.interval) / Mathf.Max(0.05f, detailDensity);
        // exponential gaps feel natural; clamp so it is never machine-gun or silent for ages
        float gap = Mathf.Clamp(-Mathf.Log(1f - UnityEngine.Random.value) * mean, mean * 0.25f, mean * 3.5f);
        a.nextShotTime = Time.time + gap;
    }

    private void FireShot(ActiveSource a, float weight)
    {
        AudioClip[] shots = a.clips.shots;
        int idx = UnityEngine.Random.Range(0, shots.Length);
        for (int tries = 0; tries < 6 && a.recent.Contains(idx) && shots.Length > 3; tries++)
            idx = UnityEngine.Random.Range(0, shots.Length);
        a.recent.Enqueue(idx);
        while (a.recent.Count > Mathf.Min(3, shots.Length - 1)) a.recent.Dequeue();

        Voice v = a.shotPool[a.nextShotVoice];
        a.nextShotVoice = (a.nextShotVoice + 1) % a.shotPool.Count;

        // somewhere around the source: random emitter + random offset in its area
        Vector3 basePoint = a.localPoints[UnityEngine.Random.Range(0, a.localPoints.Length)];
        Vector2 off = UnityEngine.Random.insideUnitCircle * a.spreadRadius;
        v.source.transform.localPosition = basePoint + new Vector3(off.x, off.y * 0.3f, off.y * 0.5f);

        v.source.Stop();
        v.source.clip = shots[idx];
        v.source.pitch = UnityEngine.Random.Range(0.93f, 1.07f);
        v.baseVolume = a.data.volume * a.clips.shotVol * UnityEngine.Random.Range(0.45f, 1f);
        v.source.volume = masterVolume * detailLevel * v.baseVolume * weight;
        v.source.Play();
    }

    // ------------------------------------------------------------- loading

    private IEnumerator SwitchTo(string memory)
    {
        while (active.Count > 0 && switchFade > 0.01f)
        {
            switchFade = Mathf.MoveTowards(switchFade, 0f, Time.deltaTime * 3f);
            yield return null;
        }
        Clear();
        switchFade = 1f;
        loadedMemory = memory;
        pendingMemory = null;
        if (string.IsNullOrEmpty(memory)) yield break;

        string path = BuildSoundMapPath(memory);
        string json = null;
        yield return ReadText(path, t => json = t);
        if (string.IsNullOrEmpty(json))
        {
            if (logLoading) Debug.Log($"[LocalizedSound] No sound map for '{memory}' ({path}). See Tools/LocalizedSound/README.md.");
            yield break;
        }

        SoundMap map;
        try { map = JsonUtility.FromJson<SoundMap>(json); }
        catch (Exception ex) { Debug.LogWarning($"[LocalizedSound] Could not parse {path}: {ex.Message}"); yield break; }
        if (map?.sources == null) yield break;

        int beds = 0;
        foreach (SoundSource s in map.sources)
        {
            if (s.emitters == null || s.emitters.Length == 0) continue;
            Clips clips = ClipsFor(s.label, s.flavor);
            if (clips.beds.Length == 0 && clips.shots.Length == 0)
            {
                Debug.LogWarning($"[LocalizedSound] '{memory}': no sounds for '{s.label}'. Add clips under Resources/{resourcesFolder}/{s.label}/ or an Override.");
                continue;
            }
            active.Add(BuildSource(s, clips));
            beds += active[^1].beds.Count;
        }
        if (logLoading) Debug.Log($"[LocalizedSound] '{memory}': {active.Count} sound sources, {beds} looping beds ({map.detector}).");
    }

    private ActiveSource BuildSource(SoundSource s, Clips clips)
    {
        bool region = s.kind == "region";
        var a = new ActiveSource { data = s, clips = clips };
        a.localPoints = Array.ConvertAll(s.emitters, p => new Vector3(p.x, p.y, p.z));
        a.spreadRadius = region ? Mathf.Max(s.radius, 0.3f) : Mathf.Max(s.radius * 0.6f, 0.1f);

        var root = new GameObject($"{s.label}{(string.IsNullOrEmpty(s.flavor) ? "" : "_" + s.flavor)}").transform;
        root.SetParent(container, false);

        if (clips.beds.Length > 0 && clips.bedVol > 0f)
        {
            // several emitters share the loudness so wide sources are not louder
            float perEmitter = s.volume * clips.bedVol / Mathf.Sqrt(a.localPoints.Length);
            var order = new List<int>(); for (int i = 0; i < clips.beds.Length; i++) order.Add(i);
            Shuffle(order);
            for (int i = 0; i < a.localPoints.Length; i++)
            {
                AudioClip clip = clips.beds[order[i % order.Count]];   // different variant per emitter
                Voice v = MakeVoice(root, $"bed_{i}", a.localPoints[i], region, s.radius);
                v.source.clip = clip;
                v.source.loop = true;
                v.source.pitch = UnityEngine.Random.Range(0.98f, 1.02f);
                v.baseVolume = perEmitter;
                v.source.Play();
                if (clip.length > 1f) v.source.time = UnityEngine.Random.Range(0f, clip.length * 0.95f);
                a.beds.Add(v);
            }
        }

        if (clips.shots.Length > 0)
        {
            for (int i = 0; i < 3; i++)
            {
                Voice v = MakeVoice(root, $"detail_{i}", a.localPoints[0], false, s.radius);
                v.source.loop = false;
                v.source.spread = region ? 30f : 0f;
                a.shotPool.Add(v);
            }
            a.nextShotTime = Time.time + UnityEngine.Random.Range(0.3f, clips.interval / Mathf.Max(0.05f, detailDensity));
        }
        return a;
    }

    private Voice MakeVoice(Transform parent, string name, Vector3 localPos, bool region, float radius)
    {
        var go = new GameObject(name);
        go.transform.SetParent(parent, false);
        go.transform.localPosition = localPos;   // splat-local (PLY) space, same as the renderer

        var src = go.AddComponent<AudioSource>();
        src.playOnAwake = false;
        src.spatialBlend = 1f;
        src.spatialize = true;                    // uses a spatializer plugin (e.g. Meta XR Audio) if one is set
        src.dopplerLevel = 0f;
        src.rolloffMode = AudioRolloffMode.Logarithmic;
        float r = Mathf.Max(radius, 0f) * transform.lossyScale.x;
        src.minDistance = Mathf.Max(region ? regionMinDistance : pointMinDistance, region ? r : r * 0.5f);
        src.maxDistance = Mathf.Max(maxDistance, src.minDistance + 1f);
        src.spread = region ? regionSpread : 0f;
        src.volume = 0f;

        AudioLowPassFilter lpf = distanceLowPass ? go.AddComponent<AudioLowPassFilter>() : null;
        if (lpf != null) lpf.cutoffFrequency = nearCutoff;
        return new Voice { source = src, lowPass = lpf };
    }

    private void Clear()
    {
        foreach (Transform child in container) Destroy(child.gameObject);
        active.Clear();
    }

    private Clips ClipsFor(string label, string flavor)
    {
        string key = label + "|" + flavor;
        if (clipCache.TryGetValue(key, out Clips c)) return c;

        c = new Clips();
        string baseDir = $"{resourcesFolder}/{label}";
        bool hasFlavor = !string.IsNullOrEmpty(flavor);

        AudioClip[] flavorBeds = hasFlavor ? Resources.LoadAll<AudioClip>($"{baseDir}/beds_{flavor}") : Array.Empty<AudioClip>();
        c.beds = flavorBeds.Length > 0 ? flavorBeds : Resources.LoadAll<AudioClip>($"{baseDir}/beds");
        var shots = new List<AudioClip>(Resources.LoadAll<AudioClip>($"{baseDir}/shots"));
        if (hasFlavor) shots.AddRange(Resources.LoadAll<AudioClip>($"{baseDir}/shots_{flavor}"));
        c.shots = shots.ToArray();

        var d = Defaults.TryGetValue(label, out var def) ? def : (5f, 1f, 1f);
        c.interval = d.Item1; c.bedVol = d.Item2; c.shotVol = d.Item3;

        foreach (var o in overrides)
        {
            if (o == null || !string.Equals(o.label, label, StringComparison.OrdinalIgnoreCase)) continue;
            if (o.beds != null && o.beds.Length > 0) c.beds = o.beds;
            if (o.shots != null && o.shots.Length > 0) c.shots = o.shots;
            c.bedVol *= o.bedVolume; c.shotVol *= o.shotVolume;
            if (o.shotInterval > 0f) c.interval = o.shotInterval;
        }
        clipCache[key] = c;
        return c;
    }

    private static void Shuffle(List<int> list)
    {
        for (int i = list.Count - 1; i > 0; i--) { int j = UnityEngine.Random.Range(0, i + 1); (list[i], list[j]) = (list[j], list[i]); }
    }

    private static string MemoryKey(string sourcePath) =>
        string.IsNullOrEmpty(sourcePath) ? null : Path.GetFileNameWithoutExtension(sourcePath);

    private string BuildSoundMapPath(string memory)
    {
        string fileName = memory + ".sounds.json";
        string basePath = Application.streamingAssetsPath.Replace('\\', '/').TrimEnd('/');
        if (basePath.Contains("://"))
        {
            string cleanFolder = (soundMapFolder ?? string.Empty).Replace('\\', '/').Trim('/');
            string[] folderSegs = cleanFolder.Split(new[] { '/' }, StringSplitOptions.RemoveEmptyEntries);
            for (int i = 0; i < folderSegs.Length; i++)
                folderSegs[i] = Uri.EscapeDataString(folderSegs[i]);
            string escapedFolder = string.Join("/", folderSegs);
            string escapedFile = Uri.EscapeDataString(fileName);
            return string.IsNullOrEmpty(escapedFolder)
                ? $"{basePath}/{escapedFile}"
                : $"{basePath}/{escapedFolder}/{escapedFile}";
        }
        return Path.Combine(Application.streamingAssetsPath, soundMapFolder, fileName);
    }

    private static IEnumerator ReadText(string path, Action<string> done)
    {
        // StreamingAssets are inside the APK on Android (Quest): read via UnityWebRequest there.
        if (path.Contains("://"))
        {
            using var req = UnityWebRequest.Get(path);
            yield return req.SendWebRequest();
            done(req.result == UnityWebRequest.Result.Success ? req.downloadHandler.text : null);
        }
        else
        {
            done(File.Exists(path) ? File.ReadAllText(path) : null);
        }
    }

    // ---------------------------------------------------------------- JSON
    [Serializable] private class Vec3 { public float x, y, z; }
    [Serializable] private class SoundSource
    {
        public string label;
        public string flavor;
        public string kind;
        public float volume = 1f;
        public float radius;
        public Vec3[] emitters;
        public string note;
    }
    [Serializable] private class SoundMap { public string memory; public string detector; public SoundSource[] sources; }

    // ---------------------------------------------------------------- Gizmos
    private void OnDrawGizmos()
    {
        if (!drawGizmos) return;
        foreach (var a in active)
        {
            Gizmos.color = new Color(1f, 0.8f, 0.1f, 0.9f);
            foreach (var v in a.beds) if (v.source != null) Gizmos.DrawWireSphere(v.source.transform.position, 0.12f);
            Gizmos.color = new Color(0.2f, 0.9f, 1f, 0.9f);
            foreach (var v in a.shotPool) if (v.source != null && v.source.isPlaying) Gizmos.DrawSphere(v.source.transform.position, 0.06f);
#if UNITY_EDITOR
            if (a.beds.Count > 0 && a.beds[0].source != null)
                UnityEditor.Handles.Label(a.beds[0].source.transform.position + Vector3.up * 0.18f, a.data.label + (string.IsNullOrEmpty(a.data.flavor) ? "" : $" ({a.data.flavor})"));
            else if (a.shotPool.Count > 0 && a.shotPool[0].source != null)
                UnityEditor.Handles.Label(container.TransformPoint(a.localPoints[0]) + Vector3.up * 0.18f, a.data.label);
#endif
        }
    }
}
