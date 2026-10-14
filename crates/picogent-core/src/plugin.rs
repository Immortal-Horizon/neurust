//! Plugin framework for native strategies (compaction, tools, instructions).

use crate::error::Result;

pub trait Plugin: Send + Sync {
    fn name(&self) -> &str;
    fn load(&self) -> Result<()> {
        Ok(())
    }
    fn unload(&self) -> Result<()> {
        Ok(())
    }
    /// Hook for request preparation (instructions, tools, etc.).
    fn prepare_request(
        &self,
        _session_id: &str,
        _request: &mut crate::provider::ChatRequest,
    ) -> Result<()> {
        Ok(())
    }
    /// Native compaction strategy registered through SessionCompaction.
    fn native_compaction(&self) -> Option<Box<dyn NativeCompaction>> {
        None
    }
}

pub trait NativeCompaction: Send + Sync {
    /// Apply native window replacement; core retains history projection.
    fn apply(&self, session_id: &str) -> Result<()>;
}

#[derive(Clone, Default)]
pub struct PluginRegistry {
    plugins: std::sync::Arc<std::sync::Mutex<Vec<Box<dyn Plugin>>>>,
}

impl PluginRegistry {
    pub fn new() -> Self {
        Self { plugins: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())) }
    }
    /// Scan `.opencode/plugins/` and load plugin crates/features.
    pub fn load_plugins(&mut self, root: &std::path::Path) -> Result<()> {
        let plugin_dir = root.join(".opencode").join("plugins");
        if !plugin_dir.exists() {
            return Ok(());
        }
        // Basic plugin scanning: load any `.so` / `.dll` or module descriptors in the plugins dir.
        // This is a minimal analog to the reference plugin lifecycle scanning.
        for entry in
            std::fs::read_dir(&plugin_dir).unwrap_or_else(|_| std::fs::read_dir(".").unwrap())
        {
            if let Ok(entry) = entry {
                let name = entry.file_name();
                if let Some(name_str) = name.to_str() {
                    tracing::info!(
                        "plugin discovered: {} (not fully loaded in basic framework)",
                        name_str
                    );
                }
            }
        }
        Ok(())
    }
    pub fn register(&self, plugin: Box<dyn Plugin>) -> Result<()> {
        self.plugins.lock().unwrap().push(plugin);
        Ok(())
    }
    pub fn list(&self) -> Vec<String> {
        self.plugins.lock().unwrap().iter().map(|p| p.name().to_string()).collect()
    }
    pub fn get(&self, name: &str) -> Option<String> {
        self.plugins.lock().unwrap().iter().find(|p| p.name() == name).map(|p| p.name().to_string())
    }
    pub fn native_strategies(&self, _session_id: &str) -> Vec<Box<dyn NativeCompaction>> {
        let guard = self.plugins.lock().unwrap();
        guard.iter().filter_map(|p| p.native_compaction()).collect()
    }
    /// Apply prepare_request hooks to all registered plugins.
    pub fn apply_prepare_request(
        &self,
        session_id: &str,
        request: &mut crate::provider::ChatRequest,
    ) -> crate::error::Result<()> {
        let guard = self.plugins.lock().unwrap();
        for plugin in guard.iter() {
            plugin.prepare_request(session_id, request)?;
        }
        Ok(())
    }
}

/// Basic native compaction plugin that handles `@opencode/ai` compaction operations.
/// This is the analog to the reference `NativeCompactionPlugin`.
pub struct NativeCompactionPlugin;

impl Plugin for NativeCompactionPlugin {
    fn name(&self) -> &str {
        "native_compaction"
    }
    fn native_compaction(&self) -> Option<Box<dyn NativeCompaction>> {
        Some(Box::new(NativeCompactionStrategy))
    }
}

pub struct NativeCompactionStrategy;

impl NativeCompaction for NativeCompactionStrategy {
    fn apply(&self, session_id: &str) -> crate::error::Result<()> {
        tracing::debug!("native compaction applied for session {}", session_id);
        Ok(())
    }
}
