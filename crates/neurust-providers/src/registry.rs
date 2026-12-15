use crate::provider::registry::Client;
use neurust_core::catalog::Catalog;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

// Providers

/// One change to the provider set.
pub enum ProviderEdit {
    /// Add a provider that was not there before.
    Add(Arc<Client>),
    /// Replace a provider in place, keeping the id.
    Replace(Arc<Client>),
    /// Stop using a provider, whatever the base config says.
    Disable(&'static str),
}

/// The provider registry: a base plus edits, replayed on every read.
///
/// The base comes from [`crate::provider::registry::Registry::build`], which is
/// where the credential and dialect resolution happens. What is added here is
/// the ability to change the set after that without rebuilding it, a runtime
/// `/provider` command, a reload, while every step still sees one consistent
/// view.
#[derive(Clone)]
pub struct ProviderRegistry {
    base: HashMap<String, Arc<Client>>,
    catalog: Catalog,
    edits: Arc<Mutex<Vec<ProviderEdit>>>,
}

impl ProviderRegistry {
    #[must_use]
    pub fn new(base: HashMap<String, Arc<Client>>, catalog: Catalog) -> Self {
        ProviderRegistry { base, catalog, edits: Arc::new(Mutex::new(Vec::new())) }
    }

    pub fn register(&self, edit: ProviderEdit) {
        self.edits.lock().unwrap_or_else(|err| err.into_inner()).push(edit);
    }

    /// The current view, derived by replaying every edit over the base.
    #[must_use]
    pub fn scope(&self) -> HashMap<String, Arc<Client>> {
        let edits = self.edits.lock().unwrap_or_else(|err| err.into_inner());
        let mut clients = self.base.clone();
        for edit in edits.iter() {
            match edit {
                ProviderEdit::Add(client) => {
                    clients.insert(client.id.clone(), Arc::clone(client));
                }
                ProviderEdit::Replace(client) => {
                    clients.insert(client.id.clone(), Arc::clone(client));
                }
                ProviderEdit::Disable(id) => {
                    clients.remove(*id);
                }
            }
        }
        clients
    }

    #[must_use]
    pub fn catalog(&self) -> &Catalog {
        &self.catalog
    }

    #[must_use]
    pub fn client(&self, id: &str) -> Option<Arc<Client>> {
        self.scope().get(id).cloned()
    }

    /// Providers with a usable credential.
    #[must_use]
    pub fn available(&self) -> Vec<Arc<Client>> {
        let mut clients: Vec<Arc<Client>> =
            self.scope().into_values().filter(|client| client.has_key).collect();
        clients.sort_by(|left, right| left.id.cmp(&right.id));
        clients
    }

    /// Providers in resolution order, disabled or not. Used for diagnostics.
    #[must_use]
    pub fn all(&self) -> Vec<Arc<Client>> {
        let mut clients: Vec<Arc<Client>> = self.scope().into_values().collect();
        clients.sort_by(|left, right| left.id.cmp(&right.id));
        clients
    }
}
