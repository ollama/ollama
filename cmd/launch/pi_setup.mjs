import { DefaultPackageManager, ModelRuntime, ProjectTrustStore, SettingsManager, getAgentDir, parseArgs } from "@earendil-works/pi-coding-agent";
import { readFileSync, realpathSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";

function isPlugin(path) {
    if (!path) return false;
    try {
        const target = realpathSync(path);
        const root = statSync(target).isDirectory() ? target : dirname(target);
        return JSON.parse(readFileSync(join(root, "package.json"), "utf8")).name === "@ollama/pi";
    } catch {
        return false;
    }
}

function checkSettings(settings) {
    for (const {path, error} of settings.drainErrors()) {
        throw new Error(`${path}: ${error.message}`);
    }
}

async function hasPlugin(packages, cwd, agentDir, npmSource, gitFallback, explicit) {
    const declared = packages.listConfiguredPackages();
    if (declared.some(pkg => isPlugin(pkg.installedPath))) return true;
    // Ask Pi to match the package identity, including pins, in a disposable
    // copy of the declarations. A missing checkout still counts as configured.
    const settings = SettingsManager.inMemory({packages: [...declared.map(pkg => pkg.source), ...explicit]});
    const copy = new DefaultPackageManager({cwd, agentDir, settingsManager: settings});
    if (copy.removeSourceFromSettings(npmSource) || copy.removeSourceFromSettings(gitFallback)) return true;
    const {extensions} = await packages.resolve();
    if (extensions.some(entry => isPlugin(entry.path))) return true;
    const temporary = await packages.resolveExtensionSources(explicit, {temporary: true});
    return temporary.extensions.some(entry => isPlugin(entry.path));
}

async function installPlugin(packages, cwd, agentDir, source) {
    await packages.install(source);
    // Resolve the new source before writing it to the user's settings.
    const settingsManager = SettingsManager.inMemory({packages: [source]});
    const probe = new DefaultPackageManager({cwd, agentDir, settingsManager});
    const {extensions} = await probe.resolve(async () => "skip");
    if (!extensions.some(entry => entry.enabled && entry.metadata.source === source && isPlugin(entry.metadata.packageRoot ?? entry.path))) {
        throw new Error(`The install completed, but Pi could not find the Ollama extension in ${source}.`);
    }
}

async function configure({cwd, agentDir: override, model, args, offline, npmSource, gitFallback, configureOnly}) {
    process.chdir(cwd);
    if (override) process.env.PI_CODING_AGENT_DIR = override;
    else delete process.env.PI_CODING_AGENT_DIR;
    const agentDir = getAgentDir();
    const options = parseArgs(args ?? []);
    const settings = SettingsManager.create(cwd, agentDir, {projectTrusted: false});
    settings.setProjectTrusted(options.projectTrustOverride ?? new ProjectTrustStore(agentDir).get(cwd)
        ?? (settings.getDefaultProjectTrust() === "always"));
    if (configureOnly || offline) {
        checkSettings(settings);
    } else if (settings.drainErrors().length) {
        return; // The session will report Pi's settings diagnostic.
    }
    let id = model;
    const enabled = settings.getGlobalSettings().enabledModels;
    if (id) {
        if (enabled !== undefined && (!Array.isArray(enabled) || enabled.some(pattern => typeof pattern !== "string"))) {
            throw new Error("settings.json: enabledModels must be an array of strings");
        }
        const catalog = await ModelRuntime.create({refreshOnCreate: false});
        const error = catalog.getError();
        if (error) throw new Error(error);
        // Pi looks up a saved model by its exact ID. Local Ollama models
        // have a tag, but a user-defined Pi model can have an untagged ID.
        if (!id.startsWith("cloud/") && !basename(id).includes(":") && !catalog.getModel("ollama", id)) {
            id += ":latest";
        }
    }
    const packages = new DefaultPackageManager({cwd, agentDir, settingsManager: settings});
    if (offline && !configureOnly) {
        const {extensions} = options.noExtensions ? {extensions: []} : await packages.resolve();
        const temporary = await packages.resolveExtensionSources(options.extensions ?? [], {temporary: true});
        if (![...extensions, ...temporary.extensions].some(entry => entry.enabled && isPlugin(entry.metadata.packageRoot ?? entry.path))) {
            if (options.noExtensions) {
                throw new Error("Offline launch requires the Ollama plugin. Remove --no-extensions or load an installed copy with -e.");
            }
            throw new Error("The Ollama plugin is unavailable offline. Run `ollama launch pi` online first, or enable an installed copy of the plugin.");
        }
        return;
    }
    // Offline configuration can save a model. Leave installation to the next online launch.
    if (!offline && !options.noExtensions && !await hasPlugin(packages, cwd, agentDir, npmSource, gitFallback, options.extensions ?? [])) {
        delete process.env.PI_OFFLINE;
        let source = npmSource;
        try {
            await installPlugin(packages, cwd, agentDir, npmSource);
        } catch (npmError) {
            if (npmError?.code === "ENOENT" && npmError.path === "npm") {
                throw new Error("npm was not found on PATH. Install Node.js LTS (includes npm) from https://nodejs.org/, then rerun `ollama launch pi`.");
            }
            source = gitFallback;
            try {
                await installPlugin(packages, cwd, agentDir, gitFallback);
            } catch (gitError) {
                const reason = gitError?.code === "ENOENT" && gitError.path === "git"
                    ? "Git is missing. Install Git to use the fallback."
                    : gitError.message;
                throw new Error(`Could not install the Ollama Pi plugin from npm: ${npmError.message}\nGit fallback failed: ${reason}`);
            }
        }
        packages.addSourceToSettings(source);
    }
    if (id) {
        settings.setDefaultModelAndProvider("ollama", id);
        const reference = `ollama/${id}`;
        if (enabled?.length && !enabled.includes(reference)) settings.setEnabledModels([...enabled, reference]);
    }
    await settings.flush();
    checkSettings(settings);
}

export default async function () {
    try {
        await configure(JSON.parse(readFileSync(0, "utf8")));
        writeFileSync(1, "ollama-pi-ready\n");
        process.exit(0);
    } catch (error) {
        writeFileSync(2, `${error.message}\n`);
        process.exit(1);
    }
}
