
const STORAGE_KEYS = {
    characters: "roleplay_space_characters",
    conversations: "roleplay_space_conversations"
};

function getStoredData(key) {
    try {
        return JSON.parse(localStorage.getItem(key)) || [];
    } catch {
        return [];
    }
}

function saveStoredData(key, data) {
    localStorage.setItem(key, JSON.stringify(data));
}

function updateDashboard() {
    const characters = getStoredData(STORAGE_KEYS.characters);
    const conversations = getStoredData(STORAGE_KEYS.conversations);

    const characterCount = document.getElementById("character-count");
    const conversationCount = document.getElementById("conversation-count");
    const settingsCharacters = document.getElementById("settings-character-count");
    const settingsConversations = document.getElementById("settings-conversation-count");

    if (characterCount) characterCount.textContent = characters.length;
    if (conversationCount) conversationCount.textContent = conversations.length;
    if (settingsCharacters) settingsCharacters.textContent = characters.length;
    if (settingsConversations) settingsConversations.textContent = conversations.length;
}

function initializeNavigation() {
    const toggle = document.querySelector(".menu-toggle");
    const navigation = document.querySelector(".navigation");

    if (!toggle || !navigation) return;

    toggle.addEventListener("click", () => {
        const isOpen = navigation.classList.toggle("open");
        toggle.setAttribute("aria-expanded", String(isOpen));
    });
}

function initializeCharacterEditor() {
    const form = document.getElementById("character-form");
    if (!form) return;

    const nameInput = document.getElementById("character-name");
    const messageInput = document.getElementById("character-message");
    const descriptionInput = document.getElementById("character-description");
    const imageInput = document.getElementById("character-image");
    const preview = document.getElementById("image-preview");
    const counter = document.getElementById("description-count");

    let imageData = null;

    descriptionInput.addEventListener("input", () => {
        counter.textContent = `${descriptionInput.value.length} / 3000`;
    });

    imageInput.addEventListener("change", () => {
        const file = imageInput.files[0];

        imageData = null;
        preview.replaceChildren();

        if (!file) {
            preview.textContent = "Image preview";
            return;
        }

        if (!file.type.startsWith("image/")) {
            alert("Please select an image file.");
            imageInput.value = "";
            preview.textContent = "Image preview";
            return;
        }

        if (file.size > 2 * 1024 * 1024) {
            alert("Images must be 2 MB or smaller.");
            imageInput.value = "";
            preview.textContent = "Image preview";
            return;
        }

        const reader = new FileReader();

        reader.onload = () => {
            imageData = reader.result;

            const image = document.createElement("img");
            image.src = imageData;
            image.alt = "Character preview";

            preview.replaceChildren(image);
        };

        reader.readAsDataURL(file);
    });

    form.addEventListener("submit", (event) => {
        event.preventDefault();

        const characters = getStoredData(STORAGE_KEYS.characters);

        const character = {
            id: crypto.randomUUID(),
            name: nameInput.value.trim(),
            image: imageData,
            firstMessage: messageInput.value.trim(),
            description: descriptionInput.value.trim(),
            createdAt: new Date().toISOString()
        };

        if (!character.name) {
            alert("Please enter a character name.");
            return;
        }

        characters.push(character);

        try {
            saveStoredData(STORAGE_KEYS.characters, characters);
        } catch {
            alert("Unable to save this character. Browser storage may be full.");
            return;
        }

        window.location.href = "characters.html";
    });
}

function initializeCharacterList() {
    const list = document.getElementById("character-list");
    const empty = document.getElementById("empty-characters");

    if (!list || !empty) return;

    function render() {
        const characters = getStoredData(STORAGE_KEYS.characters);

        list.replaceChildren();
        empty.hidden = characters.length > 0;

        characters.forEach((character) => {
            const card = document.createElement("article");
            card.className = "character-card";

            if (character.image) {
                const image = document.createElement("img");
                image.src = character.image;
                image.alt = character.name;
                card.appendChild(image);
            }

            const content = document.createElement("div");
            content.className = "character-card-content";

            const title = document.createElement("h3");
            title.textContent = character.name;

            const description = document.createElement("p");
            description.textContent = character.description || "No description provided.";

            const deleteButton = document.createElement("button");
            deleteButton.className = "character-delete";
            deleteButton.textContent = "Delete Character";

            deleteButton.addEventListener("click", () => {
                if (!confirm(`Delete ${character.name}?`)) return;

                const updated = getStoredData(STORAGE_KEYS.characters)
                    .filter(item => item.id !== character.id);

                saveStoredData(STORAGE_KEYS.characters, updated);
                updateDashboard();
                render();
            });

            content.append(title, description, deleteButton);
            card.appendChild(content);
            list.appendChild(card);
        });
    }

    render();
}

function initializeSettings() {
    const clearButton = document.getElementById("clear-data");
    if (!clearButton) return;

    clearButton.addEventListener("click", () => {
        const confirmed = confirm(
            "Are you sure? This will permanently delete all locally stored characters and conversations."
        );

        if (!confirmed) return;

        localStorage.removeItem(STORAGE_KEYS.characters);
        localStorage.removeItem(STORAGE_KEYS.conversations);

        updateDashboard();
        alert("All local data has been deleted.");
    });
}

document.addEventListener("DOMContentLoaded", () => {
    initializeNavigation();
    initializeCharacterEditor();
    initializeCharacterList();
    initializeSettings();
    updateDashboard();
});
