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
/// Tools/LocalizedSound/sound_map_builder.py, which recognises sound-making
/// things in the photo such as rivers, sea, birds or people and lifts them into
/// 3D) and places a looping 3D AudioSource at every detected point. The sounds
/// sit where the objects are in the splat, so they get louder as you move
/// towards them and quieter (and slightly muffled) as you move away.
///
/// Sounds follow the splat transform (hand moving/scaling), fade with the
/// memory's materialisation / distance-forgetting, and swap when the memory
/// library switches to another .ply.
/// </summary>
[DisallowMultipleComponent]
public class LocalizedSoundController : MonoBehaviour
{
    [Serializable]
    public class CategoryClip
    {
        [Tooltip("Category label used in the sound maps, e.g. sea_waves, birds, water_stream.")]
        public string label;
        [Tooltip("One is picked per emitter. Leave empty to use Resources/LocalizedSounds/<label>.")]
        public AudioClip[] clips;
        [Range(0f, 2f)] public float volume = 1f;
    }

    [Header("References (auto-found on this GameObject)")]
    [SerializeField] private GaussianSplatRenderer splat;
    [SerializeField] private MemoryOpacityController opacityController;

    [Header("Sound Library")]
    [Tooltip("Optional overrides. Drop real recordings in here to replace the placeholder loops.")]
    [SerializeField] private List<CategoryClip> clipOverrides = new();
    [SerializeField] private string resourcesFolder = "LocalizedSounds";
    [SerializeField] private string soundMapFolder = "SoundMaps";

    [Header("Loudness")]
    [SerializeField, Range(0f, 1f)] private float masterVolume = 0.9f;
    [SerializeField] private float fadeSpeed = 2.5f;

    [Header("3D Distance Behaviour")]
    [Tooltip("Distance (in splat units) below which a point source (bird, person, lamp) is at full volume.")]
    [SerializeField] private float pointMinDistance = 0.8f;
    [Tooltip("Distance below which a wide source (sea, river, forest) is at full volume. Its detected size is used if larger.")]
    [SerializeField] private float regionMinDistance = 1.5f;
    [SerializeField] private float maxDistance = 30f;
    [Tooltip("How wide region sources sound (degrees). Point sources are 0.")]
    [SerializeField, Range(0f, 360f)] private float regionSpread = 90f;

    [Header("Air Absorption (muffled when far)")]
    [SerializeField] private bool distanceLowPass = true;
    [SerializeField] private float nearCutoff = 22000f;
    [SerializeField] private float farCutoff = 3500f;
    [SerializeField] private float farCutoffDistance = 10f;

    [Header("Debug")]
    [SerializeField] private bool drawGizmos = true;
    [SerializeField] private bool logLoading = true;

    private class Emitter
    {
        public AudioSource source;
        public AudioLowPassFilter lowPass;
        public float baseVolume;
        public string label;
    }

    private readonly List<Emitter> emitters = new();
    private Transform container;
    private string loadedMemory;
    private string pendingMemory;
    private Coroutine loadRoutine;
    private float currentWeight;
    private float switchFade = 1f;
    private Transform listener;

    public IReadOnlyCollection<string> ActiveLabels
    {
        get { var s = new HashSet<string>(); foreach (var e in emitters) s.Add(e.label); return s; }
    }

    // ---------------------------------------------------------------------

    private void Awake()
    {
        if (splat == null) splat = GetComponent<GaussianSplatRenderer>();
        if (opacityController == null) opacityController = GetComponent<MemoryOpacityController>();

        container = new GameObject("LocalizedSounds").transform;
        container.SetParent(transform, false);
    }

    private void OnDisable()
    {
        foreach (var e in emitters)
            if (e.source != null) e.source.Pause();
    }

    private void OnEnable()
    {
        foreach (var e in emitters)
            if (e.source != null && e.source.clip != null) e.source.UnPause();
    }

    private void Update()
    {
        if (splat == null)
            return;

        // Follow whatever memory the renderer shows (initial scene value, palm
        // menu, photo recognition, ...). Wait for the splat to finish loading
        // so the sounds appear together with the memory.
        string memory = MemoryKey(splat.m_SourcePath);
        if (memory != loadedMemory && memory != pendingMemory && !splat.isLoading)
        {
            pendingMemory = memory;
            if (loadRoutine != null) StopCoroutine(loadRoutine);
            loadRoutine = StartCoroutine(SwitchTo(memory));
        }

        float target = opacityController != null ? Mathf.Clamp01(opacityController.EffectiveVisibility) : 1f;
        currentWeight = Mathf.Lerp(currentWeight, target, 1f - Mathf.Exp(-fadeSpeed * Time.deltaTime));
        ApplyVolumes(currentWeight * switchFade);
    }

    private void ApplyVolumes(float weight)
    {
        if (listener == null)
        {
            var l = FindAnyObjectByType<AudioListener>();
            if (l != null) listener = l.transform;
        }

        for (int i = 0; i < emitters.Count; i++)
        {
            Emitter e = emitters[i];
            if (e.source == null) continue;

            e.source.volume = masterVolume * e.baseVolume * weight;
            if (weight > 0.01f && !e.source.isPlaying) e.source.Play();
            else if (weight <= 0.005f && e.source.isPlaying) e.source.Pause();

            if (distanceLowPass && e.lowPass != null && listener != null)
            {
                float d = Vector3.Distance(listener.position, e.source.transform.position);
                float t = Mathf.Clamp01(d / Mathf.Max(0.01f, farCutoffDistance));
                // exponential interpolation sounds more natural for frequencies
                e.lowPass.cutoffFrequency = nearCutoff * Mathf.Pow(farCutoff / nearCutoff, t);
            }
        }
    }

    // ---------------------------------------------------------------------

    private IEnumerator SwitchTo(string memory)
    {
        // fade the old memory's sounds out quickly
        while (emitters.Count > 0 && switchFade > 0.01f)
        {
            switchFade = Mathf.MoveTowards(switchFade, 0f, Time.deltaTime * 3f);
            yield return null;
        }
        ClearEmitters();
        switchFade = 1f;
        loadedMemory = memory;
        pendingMemory = null;

        if (string.IsNullOrEmpty(memory))
            yield break;

        string path = Path.Combine(Application.streamingAssetsPath, soundMapFolder, memory + ".sounds.json");
        string json = null;
        yield return ReadText(path, t => json = t);
        if (string.IsNullOrEmpty(json))
        {
            if (logLoading) Debug.Log($"[LocalizedSound] No sound map for '{memory}' ({path}). Run Tools/LocalizedSound/sound_map_builder.py.");
            yield break;
        }

        SoundMap map;
        try { map = JsonUtility.FromJson<SoundMap>(json); }
        catch (Exception ex) { Debug.LogWarning($"[LocalizedSound] Could not parse {path}: {ex.Message}"); yield break; }
        if (map?.sources == null) yield break;

        int spawned = 0;
        foreach (SoundSource s in map.sources)
        {
            if (s.emitters == null || s.emitters.Length == 0) continue;
            AudioClip[] clips = ClipsFor(s.label, out float categoryVolume);
            if (clips == null || clips.Length == 0)
            {
                Debug.LogWarning($"[LocalizedSound] '{memory}': no clip for '{s.label}'. Add Resources/{resourcesFolder}/{s.label}.wav or a Clip Override.");
                continue;
            }

            bool region = s.kind == "region";
            // several emitters share the source's loudness so wide sources are not louder
            float perEmitter = s.volume * categoryVolume / Mathf.Sqrt(s.emitters.Length);
            for (int i = 0; i < s.emitters.Length; i++)
            {
                SpawnEmitter(s, i, clips[UnityEngine.Random.Range(0, clips.Length)], region, perEmitter);
                spawned++;
            }
        }
        if (logLoading) Debug.Log($"[LocalizedSound] '{memory}': {spawned} emitters from {map.sources.Length} sources ({map.detector}).");
    }

    private void SpawnEmitter(SoundSource s, int index, AudioClip clip, bool region, float volume)
    {
        Vec3 p = s.emitters[index];
        var go = new GameObject($"{s.label}_{index}");
        go.transform.SetParent(container, false);
        // positions are in the splat's local (PLY) space, same as the renderer
        go.transform.localPosition = new Vector3(p.x, p.y, p.z);

        var src = go.AddComponent<AudioSource>();
        src.clip = clip;
        src.loop = true;
        src.playOnAwake = false;
        src.spatialBlend = 1f;
        src.spatialize = true;          // uses the project's spatializer plugin if one is set
        src.dopplerLevel = 0f;
        src.rolloffMode = AudioRolloffMode.Logarithmic;
        float radius = Mathf.Max(s.radius, 0f) * transform.lossyScale.x;
        src.minDistance = Mathf.Max(region ? regionMinDistance : pointMinDistance, region ? radius : radius * 0.5f);
        src.maxDistance = Mathf.Max(maxDistance, src.minDistance + 1f);
        src.spread = region ? regionSpread : 0f;
        src.pitch = UnityEngine.Random.Range(0.97f, 1.03f);   // de-correlate copies of the same loop
        src.volume = 0f;

        AudioLowPassFilter lpf = distanceLowPass ? go.AddComponent<AudioLowPassFilter>() : null;
        if (lpf != null) lpf.cutoffFrequency = nearCutoff;

        src.Play();
        if (clip.length > 0.1f) src.time = UnityEngine.Random.Range(0f, clip.length * 0.95f);

        emitters.Add(new Emitter { source = src, lowPass = lpf, baseVolume = volume, label = s.label });
    }

    private void ClearEmitters()
    {
        foreach (var e in emitters)
            if (e.source != null) Destroy(e.source.gameObject);
        emitters.Clear();
    }

    private readonly Dictionary<string, AudioClip> resourceCache = new();

    private AudioClip[] ClipsFor(string label, out float volume)
    {
        volume = 1f;
        foreach (var o in clipOverrides)
        {
            if (o != null && string.Equals(o.label, label, StringComparison.OrdinalIgnoreCase))
            {
                volume = o.volume;
                if (o.clips != null && o.clips.Length > 0) return o.clips;
                break;
            }
        }
        if (!resourceCache.TryGetValue(label, out AudioClip clip))
        {
            clip = Resources.Load<AudioClip>($"{resourcesFolder}/{label}");
            resourceCache[label] = clip;
        }
        return clip != null ? new[] { clip } : null;
    }

    private static string MemoryKey(string sourcePath) =>
        string.IsNullOrEmpty(sourcePath) ? null : Path.GetFileNameWithoutExtension(sourcePath);

    private static IEnumerator ReadText(string path, Action<string> done)
    {
        // StreamingAssets live inside the APK on Android (Quest), so read them
        // with UnityWebRequest there; elsewhere a plain file read is fine.
        if (path.Contains("://") || path.Contains(":///"))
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
        public string kind;
        public float volume = 1f;
        public float radius;
        public Vec3[] emitters;
        public string note;
    }
    [Serializable] private class SoundMap
    {
        public string memory;
        public string detector;
        public SoundSource[] sources;
    }

    // ---------------------------------------------------------------- Gizmos

    private void OnDrawGizmos()
    {
        if (!drawGizmos) return;
        Gizmos.color = new Color(1f, 0.8f, 0.1f, 0.9f);
        foreach (var e in emitters)
        {
            if (e.source == null) continue;
            Vector3 p = e.source.transform.position;
            Gizmos.DrawWireSphere(p, 0.12f);
            Gizmos.color = new Color(1f, 0.8f, 0.1f, 0.15f);
            Gizmos.DrawWireSphere(p, e.source.minDistance);
            Gizmos.color = new Color(1f, 0.8f, 0.1f, 0.9f);
#if UNITY_EDITOR
            UnityEditor.Handles.Label(p + Vector3.up * 0.18f, e.label);
#endif
        }
    }
}
