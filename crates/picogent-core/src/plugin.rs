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
    fn prepare_request(&self, _session_id: &str, _request: &mut crate::provider::ChatRequest) -> Result<()> {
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
    pub fn native_strategies(&self, session_id: &str) -> Vec<Box<dyn NativeCompaction>> {
        let guard = self.plugins.lock().unwrap();
        guard.iter().filter_map(|p| p.native_compaction()).collect()
    }
}
